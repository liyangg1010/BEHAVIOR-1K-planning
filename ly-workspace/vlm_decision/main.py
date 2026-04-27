"""
VLM Decision Model Testing Framework for BEHAVIOR-1K

Implements Algorithm 1: Dynamic Environment Task Execution
  Input:  Language instruction I, Initial Scene Graph G_0
  Output: Execution trajectory tau

Usage:
    python -m vlm_decision.main --config configs/default.yaml
"""

import argparse
import os
import sys
from copy import deepcopy

import yaml

from .config_schema import TaskConfig
from .env_wrapper import EnvWrapper
from .scene_graph_serializer import SceneGraphSerializer
from .prompt_builder import PromptBuilder
from .vlm_client import VLMClient
from .action_executor import ActionExecutor
from .logger import TrajectoryLogger
from .evaluator import Evaluator


def load_config(config_path):
    """Load and merge YAML configuration."""
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)

    # If og_config_path is specified, load and merge
    og_config = {}
    if raw.get("og_config_path"):
        with open(raw["og_config_path"], "r") as f:
            og_config = yaml.safe_load(f)

    # Merge overrides on top
    og_override = raw.get("og_config_override", {})
    if og_config:
        _deep_merge(og_config, og_override)
    else:
        og_config = og_override

    raw["og_config_override"] = og_config
    return TaskConfig.from_dict(raw)


def _deep_merge(base, override):
    """Recursively merge override dict into base dict (in-place)."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def run_episode(config: TaskConfig):
    """Execute Algorithm 1 for a single episode.

    Returns:
        dict: Final metrics
    """
    print(f"[VLM Framework] Initializing environment...")
    og_config = deepcopy(config.og_config_override)
    env_wrapper = EnvWrapper(og_config, config.scene_graph, config.primitives.type)

    # Extract task info
    task_name = env_wrapper.task.activity_name
    print(f"[VLM Framework] Task: {task_name}")

    # Initialize components
    serializer = SceneGraphSerializer()
    prompt_builder = PromptBuilder(config.primitives.type)
    vlm_client = VLMClient(config.vlm, prompt_builder)
    action_executor = ActionExecutor(env_wrapper, config.primitives)
    logger = TrajectoryLogger(config.logging, task_name)
    evaluator = Evaluator(env_wrapper)

    # Get task instruction
    instruction = env_wrapper.task.activity_natural_language_goal_conditions
    available_objects = [
        name for name, entity in env_wrapper.object_scope.items()
        if not getattr(entity, 'is_system', False) and name != "agent.n.01_1"
    ]
    available_actions = prompt_builder.get_available_actions()

    print(f"[VLM Framework] Instruction: {instruction}")
    print(f"[VLM Framework] Available objects: {available_objects}")
    print(f"[VLM Framework] Available actions: {available_actions}")

    # === Algorithm 1: Dynamic Environment Task Execution ===

    # Line 1: Initialize action history H_0 <- empty, trajectory tau <- empty
    action_history = []
    trajectory = []

    # Line 2-3: Get initial observation, t <- 0
    print(f"[VLM Framework] Resetting environment...")
    scene_graph, rgb_image = env_wrapper.reset()
    t = 0
    failure_feedback = None
    consecutive_failures = 0
    termination_reason = "max_steps"

    print(f"[VLM Framework] Starting execution loop (max {config.execution.max_steps} steps)...")

    # Line 4: while True do
    while True:
        print(f"\n[Step {t}] Predicting action...")

        # Serialize scene graph
        scene_graph_text = serializer.serialize(scene_graph, env_wrapper.object_scope)

        # Log video frame
        logger.log_step(t, scene_graph_text, rgb_image, None, None, None)

        # Line 5: a_t <- VLM.predict(G_t, I, H_t, O_t)
        vlm_response = vlm_client.predict_action(
            scene_graph_text=scene_graph_text,
            instruction=instruction,
            action_history=action_history,
            rgb_image=rgb_image,
            available_actions=available_actions,
            available_objects=available_objects,
            failure_feedback=failure_feedback,
        )

        failure_feedback = None
        print(f"[Step {t}] VLM predicted: {vlm_response.action}({vlm_response.target_object})")
        print(f"[Step {t}] Reasoning: {vlm_response.reasoning}")

        # Handle parse error
        if vlm_response.action == "PARSE_ERROR":
            failure_feedback = f"Could not parse your response. {vlm_response.reasoning}"
            consecutive_failures += 1
            action_history.append({
                "action": "PARSE_ERROR",
                "target_object": "",
                "success": False,
                "error": vlm_response.reasoning,
            })
            if consecutive_failures >= config.execution.max_consecutive_failures:
                termination_reason = "consecutive_failures"
                break
            t += 1
            if t >= config.execution.max_steps:
                break
            continue

        # Line 6: if a_t == "done" then break
        if vlm_response.action == "done":
            print(f"[Step {t}] VLM signaled task completion.")
            goal_status = evaluator.get_goal_status()
            logger.log_step(t, scene_graph_text, rgb_image, vlm_response, None, goal_status)
            termination_reason = "vlm_done"
            break

        # Line 7: G_{t+1}, O_{t+1} <- Environment.step(a_t)
        print(f"[Step {t}] Executing primitive...")
        exec_result = action_executor.execute(vlm_response)

        if exec_result.success:
            print(f"[Step {t}] Execution SUCCESS ({exec_result.sim_steps_taken} sim steps)")
            consecutive_failures = 0
        else:
            print(f"[Step {t}] Execution FAILED: {exec_result.error_type} - {exec_result.error_message[:200]}")
            failure_feedback = (
                f"Action {vlm_response.action}({vlm_response.target_object}) FAILED. "
                f"Error: {exec_result.error_type} - {exec_result.error_message[:300]}. "
                f"Please choose a different action or approach."
            )
            consecutive_failures += 1

        # Get updated observations
        scene_graph, rgb_image = env_wrapper.get_observation()

        # Line 8: H_{t+1} <- H_t + [a_t]
        action_history.append({
            "action": vlm_response.action,
            "target_object": vlm_response.target_object,
            "success": exec_result.success,
            "error": exec_result.error_message if not exec_result.success else None,
        })

        # Line 9: tau <- tau union {(G_t, O_t, a_t)}
        trajectory.append({
            "step": t,
            "scene_graph_text": scene_graph_text,
            "action": vlm_response.action,
            "target_object": vlm_response.target_object,
            "reasoning": vlm_response.reasoning,
            "success": exec_result.success,
            "error_type": exec_result.error_type,
            "error_message": exec_result.error_message,
            "sim_steps": exec_result.sim_steps_taken,
        })

        # Log this step
        goal_status = evaluator.get_goal_status()
        logger.log_step(t, scene_graph_text, rgb_image, vlm_response, exec_result, goal_status)

        # Termination condition: BDDL goal predicates satisfied
        if evaluator.is_task_complete():
            print(f"[Step {t}] BDDL goal conditions satisfied!")
            termination_reason = "goal_satisfied"
            break

        # Termination condition: max consecutive failures
        if consecutive_failures >= config.execution.max_consecutive_failures:
            print(f"[Step {t}] Aborting: {consecutive_failures} consecutive failures")
            termination_reason = "consecutive_failures"
            break

        # Line 10: t <- t + 1
        t += 1

        # Termination condition: max steps
        if t >= config.execution.max_steps:
            print(f"[Step {t}] Reached max steps ({config.execution.max_steps})")
            termination_reason = "max_steps"
            break

    # === End while ===

    # Compute final metrics
    q_score = evaluator.compute_q_score()
    task_complete = evaluator.is_task_complete()
    final_metrics = {
        "task_name": task_name,
        "success": task_complete,
        "q_score": q_score,
        "total_vlm_steps": t,
        "total_sim_steps": sum(s.get("sim_steps", 0) for s in trajectory),
        "termination_reason": termination_reason,
        "primitive_type": config.primitives.type,
        "vlm_model": config.vlm.model,
    }

    # Save results
    logger.save_trajectory(trajectory, final_metrics)
    logger.finalize()

    print(f"\n{'='*60}")
    print(f"[VLM Framework] Episode complete!")
    print(f"  Task: {task_name}")
    print(f"  Success: {task_complete}")
    print(f"  Q-Score: {q_score:.4f}")
    print(f"  VLM Steps: {t}")
    print(f"  Termination: {termination_reason}")
    print(f"  Output: {logger.output_dir}")
    print(f"{'='*60}")

    return final_metrics


def main():
    parser = argparse.ArgumentParser(description="VLM Decision Model Testing Framework for BEHAVIOR-1K")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--task", type=str, default=None, help="Override task activity_name")
    parser.add_argument("--def-id", type=int, default=None, help="Override activity_definition_id")
    parser.add_argument("--inst-id", type=int, default=None, help="Override activity_instance_id")
    parser.add_argument("--primitive-type", type=str, default=None, choices=["starter", "symbolic"],
                        help="Override primitive type")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max VLM steps")
    args = parser.parse_args()

    config = load_config(args.config)

    # Apply CLI overrides
    if args.task:
        config.og_config_override["task"]["activity_name"] = args.task
    if args.def_id is not None:
        config.og_config_override["task"]["activity_definition_id"] = args.def_id
    if args.inst_id is not None:
        config.og_config_override["task"]["activity_instance_id"] = args.inst_id
    if args.primitive_type:
        config.primitives.type = args.primitive_type
    if args.max_steps is not None:
        config.execution.max_steps = args.max_steps

    metrics = run_episode(config)

    # Exit with non-zero code if task failed
    sys.exit(0 if metrics["success"] else 1)


if __name__ == "__main__":
    main()
