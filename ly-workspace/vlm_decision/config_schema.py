from dataclasses import dataclass, field
from typing import Optional


@dataclass
class VLMConfig:
    model: str = "gpt-4o"
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    api_key_env_var: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 1024
    image_detail: str = "high"
    image_resolution: list = field(default_factory=lambda: [720, 720])


@dataclass
class PrimitiveConfig:
    type: str = "starter"
    enable_head_tracking: bool = True
    always_track_eef: bool = False
    task_relevant_objects_only: bool = False
    attempts_per_primitive: int = 3


@dataclass
class ExecutionConfig:
    max_steps: int = 30
    max_consecutive_failures: int = 5


@dataclass
class LoggingConfig:
    output_dir: str = "./outputs"
    save_video: bool = True
    save_images: bool = True
    save_vlm_traces: bool = True
    video_fps: int = 30


@dataclass
class TaskConfig:
    og_config_path: Optional[str] = None
    og_config_override: dict = field(default_factory=dict)
    scene_graph: dict = field(default_factory=lambda: {
        "egocentric": False,
        "full_obs": True,
        "only_true": True,
        "merge_parallel_edges": True,
    })
    vlm: VLMConfig = field(default_factory=VLMConfig)
    primitives: PrimitiveConfig = field(default_factory=PrimitiveConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @classmethod
    def from_dict(cls, d: dict) -> "TaskConfig":
        vlm = VLMConfig(**d.get("vlm", {}))
        primitives = PrimitiveConfig(**d.get("primitives", {}))
        execution = ExecutionConfig(**d.get("execution", {}))
        logging_cfg = LoggingConfig(**d.get("logging", {}))
        default_sg = {
            "egocentric": False,
            "full_obs": True,
            "only_true": True,
            "merge_parallel_edges": True,
        }
        return cls(
            og_config_path=d.get("og_config_path"),
            og_config_override=d.get("og_config_override", {}),
            scene_graph=d.get("scene_graph", default_sg),
            vlm=vlm,
            primitives=primitives,
            execution=execution,
            logging=logging_cfg,
        )
