from dataclasses import dataclass
from typing import Optional

from omnigibson.action_primitives.starter_semantic_action_primitives import (
    StarterSemanticActionPrimitives,
    StarterSemanticActionPrimitiveSet,
)
from omnigibson.action_primitives.symbolic_semantic_action_primitives import (
    SymbolicSemanticActionPrimitives,
    SymbolicSemanticActionPrimitiveSet,
)
from omnigibson.action_primitives.action_primitive_set_base import (
    ActionPrimitiveError,
    ActionPrimitiveErrorGroup,
)

from .config_schema import PrimitiveConfig


@dataclass
class ExecutionResult:
    success: bool = False
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    sim_steps_taken: int = 0
    primitive_name: str = ""
    target_object_name: str = ""


# Map action strings to primitive enum values
STARTER_ACTION_MAP = {
    "GRASP": StarterSemanticActionPrimitiveSet.GRASP,
    "PLACE_ON_TOP": StarterSemanticActionPrimitiveSet.PLACE_ON_TOP,
    "PLACE_INSIDE": StarterSemanticActionPrimitiveSet.PLACE_INSIDE,
    "OPEN": StarterSemanticActionPrimitiveSet.OPEN,
    "CLOSE": StarterSemanticActionPrimitiveSet.CLOSE,
    "NAVIGATE_TO": StarterSemanticActionPrimitiveSet.NAVIGATE_TO,
    "RELEASE": StarterSemanticActionPrimitiveSet.RELEASE,
    "TOGGLE_ON": StarterSemanticActionPrimitiveSet.TOGGLE_ON,
    "TOGGLE_OFF": StarterSemanticActionPrimitiveSet.TOGGLE_OFF,
}

SYMBOLIC_ACTION_MAP = {
    "GRASP": SymbolicSemanticActionPrimitiveSet.GRASP,
    "PLACE_ON_TOP": SymbolicSemanticActionPrimitiveSet.PLACE_ON_TOP,
    "PLACE_INSIDE": SymbolicSemanticActionPrimitiveSet.PLACE_INSIDE,
    "OPEN": SymbolicSemanticActionPrimitiveSet.OPEN,
    "CLOSE": SymbolicSemanticActionPrimitiveSet.CLOSE,
    "NAVIGATE_TO": SymbolicSemanticActionPrimitiveSet.NAVIGATE_TO,
    "RELEASE": SymbolicSemanticActionPrimitiveSet.RELEASE,
    "TOGGLE_ON": SymbolicSemanticActionPrimitiveSet.TOGGLE_ON,
    "TOGGLE_OFF": SymbolicSemanticActionPrimitiveSet.TOGGLE_OFF,
    "SOAK_UNDER": SymbolicSemanticActionPrimitiveSet.SOAK_UNDER,
    "SOAK_INSIDE": SymbolicSemanticActionPrimitiveSet.SOAK_INSIDE,
    "WIPE": SymbolicSemanticActionPrimitiveSet.WIPE,
    "CUT": SymbolicSemanticActionPrimitiveSet.CUT,
    "PLACE_NEAR_HEATING_ELEMENT": SymbolicSemanticActionPrimitiveSet.PLACE_NEAR_HEATING_ELEMENT,
}

# Actions that don't need a target object
NO_TARGET_ACTIONS = {"RELEASE"}


class ActionExecutor:
    """Maps VLM JSON output to primitive skill calls and executes them."""

    def __init__(self, env_wrapper, config: PrimitiveConfig):
        self._env_wrapper = env_wrapper
        self._config = config
        self._primitive_type = config.type

        if config.type == "symbolic":
            self._controller = SymbolicSemanticActionPrimitives(
                env_wrapper.env, env_wrapper.robot,
            )
            self._action_map = SYMBOLIC_ACTION_MAP
        else:
            self._controller = StarterSemanticActionPrimitives(
                env_wrapper.env, env_wrapper.robot,
                enable_head_tracking=config.enable_head_tracking,
                always_track_eef=config.always_track_eef,
                task_relevant_objects_only=config.task_relevant_objects_only,
            )
            self._action_map = STARTER_ACTION_MAP

    def execute(self, vlm_response):
        """Execute a primitive action based on VLM response.

        Args:
            vlm_response: VLMResponse with action and target_object

        Returns:
            ExecutionResult
        """
        action_name = vlm_response.action
        target_name = vlm_response.target_object

        # Resolve primitive enum
        primitive = self._action_map.get(action_name)
        if primitive is None:
            return ExecutionResult(
                success=False,
                error_type="INVALID_ACTION",
                error_message=f"Unknown action '{action_name}'. Valid actions: {list(self._action_map.keys())}",
                primitive_name=action_name,
                target_object_name=target_name,
            )

        # Resolve target object (if needed)
        args = []
        if action_name not in NO_TARGET_ACTIONS:
            try:
                obj = self._env_wrapper.resolve_object(target_name)
                args.append(obj)
            except KeyError:
                return ExecutionResult(
                    success=False,
                    error_type="INVALID_OBJECT",
                    error_message=f"Object '{target_name}' not found in scene. Available: {list(self._env_wrapper.object_scope.keys())}",
                    primitive_name=action_name,
                    target_object_name=target_name,
                )

        # Execute the primitive generator
        try:
            ctrl_gen = self._controller.apply_ref(
                primitive, *args, attempts=self._config.attempts_per_primitive
            )
            sim_steps = self._execute_controller(ctrl_gen)
            return ExecutionResult(
                success=True,
                sim_steps_taken=sim_steps,
                primitive_name=action_name,
                target_object_name=target_name,
            )
        except (ActionPrimitiveError, ActionPrimitiveErrorGroup) as e:
            error_type = "UNKNOWN"
            if isinstance(e, ActionPrimitiveError):
                error_type = e.reason.name
            elif isinstance(e, ActionPrimitiveErrorGroup) and e.exceptions:
                error_type = e.exceptions[-1].reason.name
            return ExecutionResult(
                success=False,
                error_type=error_type,
                error_message=str(e)[:500],
                primitive_name=action_name,
                target_object_name=target_name,
            )
        except Exception as e:
            return ExecutionResult(
                success=False,
                error_type="RUNTIME_ERROR",
                error_message=str(e)[:500],
                primitive_name=action_name,
                target_object_name=target_name,
            )

    def _execute_controller(self, ctrl_gen):
        """Iterate primitive generator, stepping env for each action.

        Same pattern as solve_simple_task.py execute_controller().
        """
        sim_steps = 0
        for action in ctrl_gen:
            self._env_wrapper.env.step(action)
            sim_steps += 1
        return sim_steps
