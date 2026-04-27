import os
import re
import json
import base64
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from openai import OpenAI

from .config_schema import VLMConfig
from .prompt_builder import PromptBuilder, NO_TARGET_ACTIONS


@dataclass
class VLMResponse:
    action: str = ""
    target_object: str = ""
    reasoning: str = ""
    raw_response: str = ""
    raw_request: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)


class VLMClient:
    """Handles all GPT-4o API interactions for action prediction."""

    def __init__(self, config: VLMConfig, prompt_builder: PromptBuilder):
        self._config = config
        self._prompt_builder = prompt_builder

        # Resolve API key: config.api_key > env var
        api_key = config.api_key or os.environ.get(config.api_key_env_var)
        if not api_key:
            raise ValueError(
                f"API key not provided. Set it in config 'vlm.api_key' "
                f"or environment variable '{config.api_key_env_var}'"
            )

        client_kwargs = {"api_key": api_key}
        if config.base_url:
            client_kwargs["base_url"] = config.base_url

        self._client = OpenAI(**client_kwargs)
        self._system_prompt = prompt_builder.build_system_prompt()

    def predict_action(self, scene_graph_text, instruction, action_history,
                       rgb_image, available_actions, available_objects,
                       failure_feedback=None, max_retries=3):
        """Predict next action using VLM.

        Args:
            scene_graph_text: Serialized scene graph text
            instruction: Task instruction (str or list of str)
            action_history: List of previous action dicts
            rgb_image: Head camera RGB as HxWx3 uint8 numpy array
            available_actions: List of valid action names
            available_objects: List of valid BDDL object names
            failure_feedback: Optional failure message from last step
            max_retries: Max retries on parse failure

        Returns:
            VLMResponse
        """
        step_prompt = self._prompt_builder.build_step_prompt(
            instruction=instruction,
            scene_graph_text=scene_graph_text,
            action_history=action_history,
            available_objects=available_objects,
            failure_feedback=failure_feedback,
        )

        image_b64 = self._encode_image(rgb_image)

        messages = [
            {"role": "system", "content": self._system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": step_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}",
                            "detail": self._config.image_detail,
                        },
                    },
                ],
            },
        ]

        request_payload = {
            "model": self._config.model,
            "messages": messages,
            "temperature": self._config.temperature,
            "max_tokens": self._config.max_tokens,
        }

        for attempt in range(max_retries):
            try:
                response = self._client.chat.completions.create(**request_payload)
                raw_text = response.choices[0].message.content
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }

                parsed = self._parse_response(raw_text)
                action = parsed.get("action", "").upper()
                if action == "DONE":
                    action = "done"

                # Validate
                if action != "done" and action not in available_actions:
                    raise ValueError(f"Invalid action '{action}'. Valid: {available_actions + ['done']}")

                target = parsed.get("target_object", "")
                if action not in NO_TARGET_ACTIONS and target and target not in available_objects:
                    raise ValueError(f"Object '{target}' not found. Available: {available_objects}")

                # Save request without image data for logging
                log_request = {
                    "model": self._config.model,
                    "temperature": self._config.temperature,
                    "system_prompt_length": len(self._system_prompt),
                    "step_prompt": step_prompt,
                }

                return VLMResponse(
                    action=action,
                    target_object=target,
                    reasoning=parsed.get("reasoning", ""),
                    raw_response=raw_text,
                    raw_request=log_request,
                    usage=usage,
                )

            except Exception as e:
                if attempt < max_retries - 1:
                    # Add error feedback for retry
                    error_msg = f"Parse/validation error on attempt {attempt+1}: {str(e)}. Please respond with valid JSON."
                    messages.append({"role": "assistant", "content": raw_text if 'raw_text' in dir() else ""})
                    messages.append({"role": "user", "content": error_msg})
                else:
                    return VLMResponse(
                        action="PARSE_ERROR",
                        reasoning=f"Failed to parse VLM response after {max_retries} attempts: {str(e)}",
                        raw_response=raw_text if 'raw_text' in locals() else "",
                        raw_request={"model": self._config.model, "step_prompt": step_prompt},
                    )

    def _encode_image(self, rgb_image):
        """Encode RGB numpy array to base64 JPEG string."""
        h, w = self._config.image_resolution
        bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        if (bgr.shape[1], bgr.shape[0]) != (w, h):
            bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)
        _, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    def _parse_response(self, raw_text):
        """Extract JSON from VLM response, handling markdown code blocks."""
        # Try to find JSON in code block
        match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', raw_text, re.DOTALL)
        if match:
            json_str = match.group(1).strip()
        else:
            # Try to parse the whole text as JSON
            json_str = raw_text.strip()

        return json.loads(json_str)
