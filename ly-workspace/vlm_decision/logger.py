import os
import json
import time
from datetime import datetime

import numpy as np
from PIL import Image

from .config_schema import LoggingConfig


class TrajectoryLogger:
    """Full recording of an execution episode."""

    def __init__(self, config: LoggingConfig, task_name: str, run_id: str = None):
        self._config = config
        self._task_name = task_name
        self._run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create output directories
        self._output_dir = os.path.join(
            config.output_dir,
            f"{task_name}_{self._run_id}"
        )
        os.makedirs(self._output_dir, exist_ok=True)

        if config.save_images:
            self._images_dir = os.path.join(self._output_dir, "images")
            os.makedirs(self._images_dir, exist_ok=True)

        if config.save_vlm_traces:
            self._traces_dir = os.path.join(self._output_dir, "vlm_traces")
            os.makedirs(self._traces_dir, exist_ok=True)

        # Video writer
        self._video_writer = None
        self._video_frames = []

        self._start_time = datetime.now().isoformat()

    def log_step(self, step, scene_graph_text, rgb_image, vlm_response, execution_result, goal_status):
        """Record one step: save image, VLM trace."""
        # Save RGB image
        if self._config.save_images and rgb_image is not None:
            img_path = os.path.join(self._images_dir, f"step_{step:03d}.png")
            Image.fromarray(rgb_image).save(img_path)

        # Save VLM trace
        if self._config.save_vlm_traces and vlm_response is not None:
            trace = {
                "step": step,
                "timestamp": datetime.now().isoformat(),
                "request": vlm_response.raw_request,
                "response": {
                    "raw_text": vlm_response.raw_response,
                    "parsed": {
                        "reasoning": vlm_response.reasoning,
                        "action": vlm_response.action,
                        "target_object": vlm_response.target_object,
                    },
                    "usage": vlm_response.usage,
                },
                "execution": None,
                "goal_status": goal_status,
            }
            if execution_result is not None:
                trace["execution"] = {
                    "success": execution_result.success,
                    "error_type": execution_result.error_type,
                    "error_message": execution_result.error_message,
                    "sim_steps_taken": execution_result.sim_steps_taken,
                }
            trace_path = os.path.join(self._traces_dir, f"step_{step:03d}.json")
            with open(trace_path, "w") as f:
                json.dump(trace, f, indent=2, ensure_ascii=False)

        # Collect video frame
        if self._config.save_video and rgb_image is not None:
            self._video_frames.append(rgb_image.copy())

    def save_trajectory(self, trajectory, final_metrics):
        """Write final trajectory.json and metrics.json."""
        traj_data = {
            "task_name": self._task_name,
            "run_id": self._run_id,
            "start_time": self._start_time,
            "end_time": datetime.now().isoformat(),
            "steps": trajectory,
            "metrics": final_metrics,
        }
        traj_path = os.path.join(self._output_dir, "trajectory.json")
        with open(traj_path, "w") as f:
            json.dump(traj_data, f, indent=2, ensure_ascii=False)

        metrics_path = os.path.join(self._output_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(final_metrics, f, indent=2, ensure_ascii=False)

    def finalize(self):
        """Write video file from collected frames."""
        if self._config.save_video and self._video_frames:
            self._save_video()

    def _save_video(self):
        """Save collected frames as MP4 video."""
        try:
            import cv2
            video_path = os.path.join(self._output_dir, "video.mp4")
            h, w = self._video_frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(video_path, fourcc, self._config.video_fps, (w, h))
            for frame in self._video_frames:
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                writer.write(bgr)
            writer.release()
        except ImportError:
            # Fallback: save frames as individual images if cv2 not available
            frames_dir = os.path.join(self._output_dir, "video_frames")
            os.makedirs(frames_dir, exist_ok=True)
            for i, frame in enumerate(self._video_frames):
                Image.fromarray(frame).save(os.path.join(frames_dir, f"frame_{i:05d}.png"))

    @property
    def output_dir(self):
        return self._output_dir
