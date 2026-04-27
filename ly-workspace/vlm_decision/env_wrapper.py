import numpy as np
import torch as th
from copy import deepcopy

import omnigibson as og
from omnigibson.sensors import VisionSensor
from bddl.activity import evaluate_goal_conditions


class EnvWrapper:
    """Wraps og.Environment to provide scene graph, RGB observations, and goal checking."""

    def __init__(self, og_config, scene_graph_config, primitive_type):
        config = deepcopy(og_config)

        # Inject scene_graph config so env creates a SceneGraphBuilder
        config["scene_graph"] = scene_graph_config

        # Set grasping_mode based on primitive type
        if "robots" in config:
            for robot_cfg in config["robots"]:
                robot_cfg["grasping_mode"] = "sticky" if primitive_type == "symbolic" else "physical"

        self._env = og.Environment(configs=config)
        self._head_sensor = self._find_head_sensor()

        # Cache initial predicate states for q_score calculation
        self._initial_predicate_states = None

    def _find_head_sensor(self):
        """Find the head camera sensor on the robot."""
        for sensor in self.robot._sensors.values():
            if isinstance(sensor, VisionSensor) and "zed_link" in sensor.name:
                return sensor
        for sensor in self.robot._sensors.values():
            if isinstance(sensor, VisionSensor) and "head" in sensor.name:
                return sensor
        for sensor in self.robot._sensors.values():
            if isinstance(sensor, VisionSensor) and "rgb" in sensor.modalities:
                return sensor
        raise RuntimeError("Could not find head camera sensor on robot")

    def reset(self):
        """Reset environment and return initial observations.

        Returns:
            tuple: (scene_graph: nx.DiGraph, rgb_image: np.ndarray)
        """
        self._env.reset()

        # Let objects settle
        for _ in range(10):
            og.sim.step()

        # Cache initial predicate states for q_score
        self._initial_predicate_states = [
            [pred.evaluate() for pred in option]
            for option in self.task.ground_goal_state_options
        ]

        scene_graph = self.get_scene_graph()
        rgb = self.get_head_camera_rgb()
        return scene_graph, rgb

    def get_observation(self):
        """Get current scene graph and head camera RGB without stepping.

        Returns:
            tuple: (scene_graph: nx.DiGraph, rgb_image: np.ndarray)
        """
        scene_graph = self.get_scene_graph()
        rgb = self.get_head_camera_rgb()
        return scene_graph, rgb

    def get_head_camera_rgb(self):
        """Get RGB image from head camera as HxWx3 uint8 numpy array."""
        obs_dict = self._head_sensor.get_obs()[0]
        rgb_tensor = obs_dict["rgb"]
        # RGB tensor is (H, W, 4) RGBA uint8 — take first 3 channels
        rgb = rgb_tensor[..., :3].cpu().numpy().astype(np.uint8)
        return rgb

    def get_scene_graph(self):
        """Get current scene graph as NetworkX DiGraph."""
        return self._env.get_scene_graph()

    def resolve_object(self, bddl_name):
        """Map BDDL instance name to simulator object.

        Args:
            bddl_name: BDDL instance name (e.g., 'bowl.n.01_1')

        Returns:
            BaseObject: The simulator object

        Raises:
            KeyError: If bddl_name not found in object_scope
        """
        entity = self.object_scope[bddl_name]
        return entity.wrapped_obj if hasattr(entity, 'wrapped_obj') else entity

    def check_goal(self):
        """Check if task goal conditions are satisfied.

        Returns:
            tuple: (done: bool, goal_status: dict, q_score: float)
        """
        goal_status = self._get_goal_status()
        done = len(goal_status["unsatisfied"]) == 0 and len(goal_status["satisfied"]) > 0
        q_score = self._compute_q_score()
        return done, goal_status, q_score

    def _get_goal_status(self):
        """Get current goal predicate satisfaction status."""
        satisfied = []
        unsatisfied = []
        if self.task.ground_goal_state_options:
            for pred in self.task.ground_goal_state_options[0]:
                pred_str = str(pred)
                if pred.evaluate():
                    satisfied.append(pred_str)
                else:
                    unsatisfied.append(pred_str)
        return {"satisfied": satisfied, "unsatisfied": unsatisfied}

    def _compute_q_score(self):
        """Compute q_score mirroring TaskMetric logic."""
        if not self.task.ground_goal_state_options:
            return 0.0

        # Check if task is fully complete
        all_satisfied = all(
            pred.evaluate()
            for pred in self.task.ground_goal_state_options[0]
        )
        if all_satisfied:
            return 1.0

        if self._initial_predicate_states is None:
            return 0.0

        # Partial credit: max progress across groundings
        return max(
            sum(
                int(not initially_true and pred.evaluate())
                for pred, initially_true in zip(option, option_initial)
            ) / max(len(option), 1)
            for option, option_initial in zip(
                self.task.ground_goal_state_options,
                self._initial_predicate_states,
            )
        )

    @property
    def env(self):
        return self._env

    @property
    def robot(self):
        return self._env.robots[0]

    @property
    def task(self):
        return self._env.task

    @property
    def object_scope(self):
        return self.task.object_scope
