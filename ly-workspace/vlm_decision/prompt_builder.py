STARTER_ACTIONS = [
    "GRASP", "PLACE_ON_TOP", "PLACE_INSIDE", "OPEN", "CLOSE",
    "NAVIGATE_TO", "RELEASE", "TOGGLE_ON", "TOGGLE_OFF",
]

SYMBOLIC_EXTRA_ACTIONS = [
    "SOAK_UNDER", "SOAK_INSIDE", "WIPE", "CUT", "PLACE_NEAR_HEATING_ELEMENT",
]

ACTION_DESCRIPTIONS = {
    "GRASP": "Pick up an object. Robot must not already be holding something in that hand.",
    "PLACE_ON_TOP": "Place the held object on top of another object. Must be holding something.",
    "PLACE_INSIDE": "Place the held object inside another object (e.g., container, fridge). Must be holding something.",
    "OPEN": "Open an openable object (e.g., fridge, cabinet, drawer).",
    "CLOSE": "Close an openable object.",
    "NAVIGATE_TO": "Move the robot near a target object.",
    "RELEASE": "Release the currently held object, letting it fall to the ground. No target_object needed.",
    "TOGGLE_ON": "Turn on a toggleable object (e.g., stove, lamp).",
    "TOGGLE_OFF": "Turn off a toggleable object.",
    "SOAK_UNDER": "Soak the held object under a fluid source.",
    "SOAK_INSIDE": "Soak the held object in fluid within a container.",
    "WIPE": "Wipe the target object with the currently held object.",
    "CUT": "Cut/slice/dice the target object with the currently held object.",
    "PLACE_NEAR_HEATING_ELEMENT": "Place the held object near a heating element.",
}

NO_TARGET_ACTIONS = {"RELEASE", "done"}


class PromptBuilder:
    """Constructs system prompt and per-step user prompts for VLM."""

    def __init__(self, primitive_type="starter"):
        self._primitive_type = primitive_type
        self._actions = list(STARTER_ACTIONS)
        if primitive_type == "symbolic":
            self._actions.extend(SYMBOLIC_EXTRA_ACTIONS)

    def get_available_actions(self):
        return list(self._actions)

    def build_system_prompt(self):
        actions_text = "\n".join(
            f"- {name}(object): {ACTION_DESCRIPTIONS[name]}"
            for name in self._actions
        )

        return f"""You are a robot task planner controlling an R1Pro dual-arm mobile manipulator in a simulated household environment.

Your job is to complete the given task by selecting one action at a time. You will receive:
1. A text description of the current scene state (objects, their properties, and spatial relations)
2. An RGB image from the robot's head camera showing what it currently sees
3. The task instruction describing what you need to accomplish
4. Your previous action history with success/failure outcomes

AVAILABLE ACTIONS:
{actions_text}

RULES:
1. You can only hold ONE object at a time per hand.
2. Objects are referenced by their exact BDDL instance name (e.g., "bowl.n.01_1"). Use the exact names from the OBJECTS list.
3. When an action fails, analyze the error message and adjust your strategy accordingly.
4. Output "done" when you believe the task is complete.
5. Think step by step about what needs to happen to achieve the goal conditions.

RESPONSE FORMAT:
You must respond with a JSON object inside a ```json code block:
```json
{{
  "reasoning": "<brief explanation of your current plan and why you chose this action>",
  "action": "<ACTION_NAME>",
  "target_object": "<bddl_instance_name>"
}}
```

For RELEASE (no target needed):
```json
{{
  "reasoning": "<explanation>",
  "action": "RELEASE"
}}
```

When the task is complete:
```json
{{
  "reasoning": "<explanation of why you believe the task is done>",
  "action": "done"
}}
```"""

    def build_step_prompt(self, instruction, scene_graph_text, action_history,
                          available_objects, failure_feedback=None):
        parts = []

        # Task instruction
        if isinstance(instruction, (list, tuple)):
            instr_text = "\n".join(f"- {c}" for c in instruction)
        else:
            instr_text = str(instruction)
        parts.append(f"TASK GOAL CONDITIONS:\n{instr_text}")

        # Scene graph
        parts.append(f"\n{scene_graph_text}")

        # Action history
        if action_history:
            history_lines = []
            for i, h in enumerate(action_history):
                target = h.get("target_object", "")
                target_str = f"({target})" if target else ""
                status = "SUCCESS" if h.get("success") else f"FAILED: {h.get('error', 'unknown')}"
                history_lines.append(f"Step {i+1}: {h['action']}{target_str} -> {status}")
            parts.append(f"\nACTION HISTORY (last {len(action_history)} actions):\n" + "\n".join(history_lines))
        else:
            parts.append("\nACTION HISTORY: (none yet - this is the first step)")

        # Failure feedback
        if failure_feedback:
            parts.append(f"\nLAST ACTION FEEDBACK: {failure_feedback}")

        # Available objects
        parts.append(f"\nAVAILABLE OBJECTS: {', '.join(available_objects)}")

        parts.append("\nWhat is your next action?")

        return "\n".join(parts)
