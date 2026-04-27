# VLM Decision Model Testing Framework for BEHAVIOR-1K

## Context

We need to build a framework to test a VLM-based decision model on BEHAVIOR-1K household tasks. The framework implements a closed-loop Algorithm 1: at each step, a VLM (GPT-4o) observes the scene graph + RGB image, predicts a high-level action (e.g., GRASP, NAVIGATE_TO), and the framework executes it via BEHAVIOR-1K's primitive skills. Failures are fed back to the VLM for re-planning.

## Design Decisions (Confirmed)

| Decision | Choice |
|----------|--------|
| Action level | Both StarterSemantic (physics) and Symbolic (teleport), switchable via config |
| VLM | GPT-4o via OpenAI API |
| Model input | Scene graph text + head camera RGB |
| Object reference | BDDL instance names (e.g., `bowl.n.01_1`) |
| VLM output | Structured JSON |
| Primitive failure | Feed error back to VLM for re-decision |
| Robot | R1Pro (dual-arm) |
| Camera | Head camera only |
| Termination | BDDL goal check + VLM "done" + max steps |
| Config | YAML file |
| Logging | Full: JSON trajectory + video + images + VLM traces |
| Batch | Single task first |

## File Structure

```
ly-workspace/
  configs/
    default.yaml              # Default task config with all parameters
  vlm_decision/
    __init__.py
    main.py                   # Entry point: load config, run Algorithm 1 loop
    config_schema.py          # Dataclasses for config validation
    env_wrapper.py            # Wraps og.Environment: scene graph, obs, goal checking
    vlm_client.py             # GPT-4o API: prompt assembly, call, JSON parsing
    action_executor.py        # Maps VLM JSON -> primitive calls, executes, returns status
    scene_graph_serializer.py # NetworkX DiGraph -> structured text
    prompt_builder.py         # System prompt + per-step prompt templates
    logger.py                 # Full trajectory recording
    evaluator.py              # q_score calculation, goal status
```

## Module Interfaces

### 1. `config_schema.py`
Dataclasses: `VLMConfig`, `PrimitiveConfig`, `ExecutionConfig`, `LoggingConfig`, `TaskConfig`.
- `TaskConfig` holds everything: OG env config path + overrides, scene_graph settings, VLM/primitive/execution/logging sub-configs.

### 2. `env_wrapper.py` - `EnvWrapper`
Wraps `og.Environment` (from `OmniGibson/omnigibson/envs/env_base.py`).

```python
class EnvWrapper:
    def __init__(self, og_config: dict, scene_graph_config: dict, primitive_type: str)
    def reset(self) -> tuple[nx.DiGraph, np.ndarray]    # (scene_graph, rgb)
    def get_observation(self) -> tuple[nx.DiGraph, np.ndarray]
    def get_head_camera_rgb(self) -> np.ndarray          # from robot sensors
    def get_scene_graph(self) -> nx.DiGraph               # from env.get_scene_graph()
    def resolve_object(self, bddl_name: str) -> BaseObject
    def check_goal(self) -> tuple[bool, dict, float]     # (done, goal_status, q_score)
    @property env, robot, task, object_scope
```

Key details:
- Injects `scene_graph` config into og config before creating `og.Environment` (line 124 of `env_base.py`)
- Uses `egocentric=False, full_obs=True, only_true=True, merge_parallel_edges=True`
- Head camera: find sensor with "zed_link" in `robot._sensors`
- `object_scope`: from `env.task.object_scope` (maps str -> `BDDLEntity`)
- `grasping_mode`: set to `"physical"` for starter primitives, `"sticky"` for symbolic

### 3. `scene_graph_serializer.py` - `SceneGraphSerializer`

```python
class SceneGraphSerializer:
    def serialize(self, graph: nx.DiGraph, object_scope: dict) -> str
```

Output format:
```
=== SCENE STATE ===
OBJECTS:
- bowl.n.01_1 (category: bowl) [states: ]
- fridge.n.01_1 (category: fridge) [states: open=True]

RELATIONS:
- bowl.n.01_1 ontop countertop.n.01_1
- apple.n.01_1 inside fridge.n.01_1

ROBOT STATUS:
- Left hand: empty
- Right hand: holding carving_knife.n.01_1
```

Implementation: build reverse lookup `{id(entity.wrapped_obj): bddl_name}` from `object_scope`, iterate graph nodes/edges, filter out robot nodes and system entities.

### 4. `vlm_client.py` - `VLMClient`

```python
@dataclass
class VLMResponse:
    action: str               # "GRASP", "PLACE_ON_TOP", "done", etc.
    target_object: str        # BDDL name or empty for RELEASE/done
    reasoning: str            # VLM's explanation
    raw_response: str
    raw_request: dict
    usage: dict

class VLMClient:
    def __init__(self, config: VLMConfig)
    def predict_action(self, scene_graph_text, instruction, action_history,
                       rgb_image, available_actions, available_objects,
                       failure_feedback=None) -> VLMResponse
```

Uses OpenAI Python SDK. Image sent as base64 JPEG via vision API. Parses JSON from markdown code blocks in response. Up to 3 retries on parse failure before counting as failed step.

### 5. `prompt_builder.py` - `PromptBuilder`

**System prompt**: Defines the robot role, lists available actions (GRASP, PLACE_ON_TOP, PLACE_INSIDE, OPEN, CLOSE, NAVIGATE_TO, RELEASE, TOGGLE_ON, TOGGLE_OFF + symbolic extras), rules (one object at a time, use exact BDDL names), and required JSON output format.

**Per-step prompt**: Assembles task instruction, goal conditions (from `task.activity_natural_language_goal_conditions`), scene graph text, action history, failure feedback (if any), available objects list.

### 6. `action_executor.py` - `ActionExecutor`

```python
@dataclass
class ExecutionResult:
    success: bool
    error_type: str | None    # PRE_CONDITION_ERROR, PLANNING_ERROR, etc.
    error_message: str | None
    sim_steps_taken: int

class ActionExecutor:
    def __init__(self, env_wrapper, config: PrimitiveConfig)
    def execute(self, vlm_response: VLMResponse) -> ExecutionResult
```

Creates `StarterSemanticActionPrimitives` or `SymbolicSemanticActionPrimitives` based on config.
- Maps action string -> enum value
- Resolves BDDL name -> simulator object via `env_wrapper.resolve_object()`
- Calls `controller.apply_ref(primitive, obj)` which returns a **generator**
- Iterates generator, calling `env.step(action)` for each yielded action (same pattern as `solve_simple_task.py:16-18`)
- Catches `ActionPrimitiveError` / `ActionPrimitiveErrorGroup`, extracts error reason and message

### 7. `logger.py` - `TrajectoryLogger`

Output structure per run:
```
outputs/{task_name}_{timestamp}/
  trajectory.json    # Full trajectory + final metrics
  vlm_traces/
    step_000.json    # Full VLM request/response (image path ref, not inline base64)
  images/
    step_000.png     # Head camera RGB per step
  video.mp4          # Continuous video
```

### 8. `evaluator.py` - `Evaluator`

```python
class Evaluator:
    def __init__(self, env_wrapper)
    def compute_q_score(self) -> float     # Mirrors TaskMetric logic
    def get_goal_status(self) -> dict      # {"satisfied": [...], "unsatisfied": [...]}
    def is_task_complete(self) -> bool
```

Uses `evaluate_goal_conditions()` from bddl and `task.ground_goal_state_options`.

### 9. `main.py` - Main Loop (Algorithm 1)

```python
def run_episode(config: TaskConfig) -> dict:
    # Setup
    env_wrapper = EnvWrapper(og_config, scene_graph_config, primitive_type)
    vlm_client = VLMClient(config.vlm)
    action_executor = ActionExecutor(env_wrapper, config.primitives)
    serializer = SceneGraphSerializer()
    prompt_builder = PromptBuilder(config.primitives.type)
    logger = TrajectoryLogger(config.logging, task_name)
    evaluator = Evaluator(env_wrapper)

    instruction = env_wrapper.task.activity_natural_language_goal_conditions
    action_history, trajectory = [], []
    scene_graph, rgb = env_wrapper.reset()
    t, failure_feedback = 0, None

    while True:
        sg_text = serializer.serialize(scene_graph, env_wrapper.object_scope)
        vlm_resp = vlm_client.predict_action(sg_text, instruction, action_history,
                                              rgb, ..., failure_feedback)
        failure_feedback = None

        if vlm_resp.action == "done":
            break

        result = action_executor.execute(vlm_resp)
        if not result.success:
            failure_feedback = f"Action {vlm_resp.action}({vlm_resp.target_object}) FAILED: {result.error_type} - {result.error_message}"

        scene_graph, rgb = env_wrapper.get_observation()
        action_history.append({...})
        trajectory.append({...})
        logger.log_step(...)

        if evaluator.is_task_complete():
            break
        t += 1
        if t >= config.execution.max_steps:
            break

    metrics = {"q_score": evaluator.compute_q_score(), "success": evaluator.is_task_complete(), ...}
    logger.save_trajectory(trajectory, metrics)
    return metrics
```

CLI: `python -m vlm_decision.main --config configs/default.yaml`

## YAML Config Schema

```yaml
# Task
og_config_path: null
og_config_override:
  env: {action_frequency: 30, physics_frequency: 120}
  scene: {type: InteractiveTraversableScene, scene_model: house_double_floor_lower}
  robots:
    - type: R1Pro
      obs_modalities: [rgb]
      grasping_mode: physical  # "physical" for starter, "sticky" for symbolic
  task:
    type: BehaviorTask
    activity_name: picking_up_trash
    activity_definition_id: 0
    activity_instance_id: 0
    online_object_sampling: false
    use_presampled_robot_pose: true

# Scene graph
scene_graph:
  egocentric: false
  full_obs: true
  only_true: true
  merge_parallel_edges: true

# VLM
vlm:
  model: gpt-4o
  api_key_env_var: OPENAI_API_KEY
  temperature: 0.0
  max_tokens: 1024
  image_detail: high
  image_resolution: [720, 720]

# Primitives
primitives:
  type: starter    # "starter" or "symbolic"
  enable_head_tracking: true
  attempts_per_primitive: 3

# Execution
execution:
  max_steps: 30
  max_consecutive_failures: 5

# Logging
logging:
  output_dir: ./outputs
  save_video: true
  save_images: true
  save_vlm_traces: true
```

## Key Reusable Existing Code

| What | File |
|------|------|
| Environment class | `OmniGibson/omnigibson/envs/env_base.py` - `Environment` |
| Scene graph builder | `OmniGibson/omnigibson/scene_graphs/graph_builder.py` - `SceneGraphBuilder` |
| Starter primitives | `OmniGibson/omnigibson/action_primitives/starter_semantic_action_primitives.py` |
| Symbolic primitives | `OmniGibson/omnigibson/action_primitives/symbolic_semantic_action_primitives.py` |
| BehaviorTask | `OmniGibson/omnigibson/tasks/behavior_task.py` |
| Primitive usage pattern | `OmniGibson/omnigibson/examples/action_primitives/solve_simple_task.py` |
| R1Pro config | `OmniGibson/omnigibson/configs/r1pro_behavior.yaml` |
| Goal evaluation | `bddl.activity.evaluate_goal_conditions` |
| Task metric | `OmniGibson/omnigibson/metrics/task_metric.py` |

## Implementation Order

1. `config_schema.py` + `configs/default.yaml` - data structures
2. `env_wrapper.py` - get env running, verify obs + scene graph
3. `scene_graph_serializer.py` - verify text output
4. `prompt_builder.py` - inspect prompt quality
5. `vlm_client.py` - OpenAI API integration
6. `action_executor.py` - primitive execution bridge
7. `logger.py` - recording
8. `evaluator.py` - q_score
9. `main.py` - wire everything into Algorithm 1

## Verification

1. **Unit**: Run env_wrapper standalone, verify reset returns valid scene graph + RGB
2. **Integration**: Run with a hardcoded action sequence (no VLM) to test executor + logger
3. **End-to-end**: Run full loop with GPT-4o on `picking_up_trash` (simple task), check:
   - VLM receives correct prompt with scene graph + image
   - Actions parse and execute correctly
   - Failure feedback works (intentionally trigger a failure)
   - Termination triggers on goal satisfaction
   - trajectory.json + video + images + vlm_traces all saved correctly
   - q_score computed correctly
