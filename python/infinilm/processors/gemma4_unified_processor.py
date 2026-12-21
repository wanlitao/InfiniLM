import json
import os

from typing_extensions import override

from ..llm.scheduler import SchedulerOutput
from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor


class Gemma4UnifiedProcessor(BasicLLMProcessor):
    """Encoder-free Gemma 4 unified multimodal input adapter."""

    def __init__(self, model_dir_path: str):
        from transformers import AutoProcessor, AutoTokenizer

        self.pixel_values_dtype = None
        self.image_token_id = 258880
        self.audio_token_id = 258881
        self.input_dtype_name = "bfloat16"
        config_path = os.path.join(model_dir_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as handle:
                config_json = json.load(handle)
            self.image_token_id = int(config_json.get("image_token_id", self.image_token_id))
            self.audio_token_id = int(config_json.get("audio_token_id", self.audio_token_id))
            dtype_name = (
                config_json.get("dtype")
                or config_json.get("torch_dtype")
                or config_json.get("text_config", {}).get("dtype")
                or config_json.get("text_config", {}).get("torch_dtype")
            )
            if dtype_name is not None:
                self.input_dtype_name = str(dtype_name)
                try:
                    import torch

                    self.pixel_values_dtype = getattr(torch, self.input_dtype_name)
                except (ImportError, AttributeError):
                    self.pixel_values_dtype = None
        try:
            self.processor = AutoProcessor.from_pretrained(
                model_dir_path, trust_remote_code=True
            )
            self.tokenizer = self.processor.tokenizer
        except Exception:
            self.processor = None
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_dir_path, trust_remote_code=True
            )

    @override
    def __call__(
        self,
        prompt,
        images=None,
        videos=None,
        audios=None,
        return_tensors: str = None,
        **kwargs,
    ) -> dict:
        if videos:
            raise NotImplementedError("Gemma 4 unified video input is not implemented")
        if not images and not audios:
            return self.tokenizer(
                prompt,
                return_tensors=return_tensors,
                add_special_tokens=False,
            )
        if self.processor is None:
            raise RuntimeError("Gemma 4 unified multimodal processor is not available")
        call_kwargs = dict(kwargs)
        media_kwargs = {}
        if images:
            media_kwargs["images"] = images
        if audios:
            media_kwargs["audio"] = audios
        processed = self.processor(
            text=prompt,
            return_tensors=return_tensors or "pt",
            add_special_tokens=False,
            **media_kwargs,
            **call_kwargs,
        )
        if (
            "image_position_ids" not in processed
            and "pixel_position_ids" in processed
        ):
            processed["image_position_ids"] = processed["pixel_position_ids"]
        self._append_image_bound(processed)
        self._append_audio_bound(processed)
        return processed

    def _token_ids(self, processed_inputs):
        import torch

        input_ids = processed_inputs["input_ids"]
        if isinstance(input_ids, torch.Tensor):
            return input_ids.flatten().tolist()
        if input_ids and isinstance(input_ids[0], list):
            return [int(token) for token in input_ids[0]]
        return [int(token) for token in input_ids]

    def _append_bound(self, processed_inputs, token_id, key):
        import torch

        if "input_ids" not in processed_inputs:
            return
        token_ids = self._token_ids(processed_inputs)
        bounds = []
        index = 0
        while index < len(token_ids):
            if int(token_ids[index]) != token_id:
                index += 1
                continue
            start = index
            while index < len(token_ids) and int(token_ids[index]) == token_id:
                index += 1
            bounds.append([start, index])
        processed_inputs[key] = torch.tensor(bounds, dtype=torch.int64)

    def _append_image_bound(self, processed_inputs):
        self._append_bound(processed_inputs, self.image_token_id, "image_bound")

    def _append_audio_bound(self, processed_inputs):
        self._append_bound(processed_inputs, self.audio_token_id, "audio_bound")

    @override
    def apply_chat_template(
        self,
        conversation,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        **kwargs,
    ):
        normalized_conversation = []
        for message in conversation:
            content = message["content"]
            if not isinstance(content, list):
                normalized_conversation.append(message)
                continue
            normalized_content = []
            for item in content:
                item_type = item.get("type")
                if item_type == "text":
                    normalized_content.append({"type": "text", "text": item.get("text", "")})
                elif item_type in ("image", "image_url"):
                    normalized_content.append({"type": "image"})
                elif item_type in ("audio", "audio_url", "input_audio"):
                    normalized_content.append({"type": "audio"})
                elif item_type in ("video", "video_url"):
                    raise NotImplementedError("Gemma 4 unified video input is not implemented")
                else:
                    raise NotImplementedError(
                        f"Unsupported Gemma 4 unified content type: {item_type}"
                    )
            normalized_conversation.append(
                {
                    **message,
                    "role": message.get("role", "user"),
                    "content": normalized_content,
                }
            )
        template_owner = self.processor if self.processor is not None else self.tokenizer
        return template_owner.apply_chat_template(
            conversation=normalized_conversation,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    @override
    def build_model_inputs(
        self,
        scheduler_output: SchedulerOutput | StaticSchedulerOutput,
        temperature: float = 1.0,
        top_p: float = 0.8,
        top_k: int = 1,
        **kwargs,
    ) -> dict:
        model_inputs = super().build_model_inputs(
            scheduler_output, temperature, top_p, top_k, **kwargs
        )
        if isinstance(scheduler_output, StaticSchedulerOutput):
            if scheduler_output.is_prefill:
                self._append_mm_inputs(model_inputs, scheduler_output)
        elif isinstance(scheduler_output, SchedulerOutput):
            if scheduler_output.is_prefill:
                self._append_mm_inputs(model_inputs, scheduler_output)
        else:
            raise ValueError(
                "scheduler_output must be an instance of SchedulerOutput or StaticSchedulerOutput"
            )
        return model_inputs

    def _req_compute_window(self, req, scheduler_output):
        if isinstance(scheduler_output, StaticSchedulerOutput):
            num_cached = scheduler_output.prefix_hit_len
            tokens = req.get_input_tokens()
            compute_len = len(tokens) - num_cached
            return num_cached, compute_len
        num_cached = req.num_local_cached_tokens
        if req.num_scheduled_tokens is not None:
            compute_len = req.num_scheduled_tokens
        else:
            compute_len = len(req.get_input_tokens()) - num_cached
        return num_cached, compute_len

    def _append_mm_inputs(self, model_inputs, scheduler_output) -> None:
        import torch

        from .. import _core as infinicore

        pixel_values = []
        image_position_ids = []
        image_bound = []
        image_req_ids = []
        input_features = []
        audio_bound = []
        audio_req_ids = []

        decode_count = (
            0
            if isinstance(scheduler_output, StaticSchedulerOutput)
            else scheduler_output.num_decode_requests
        )
        for req_id, req in enumerate(scheduler_output.scheduled_requests):
            if req_id < decode_count:
                continue
            processed = req.processed_inputs
            if processed is None:
                continue
            num_cached, compute_len = self._req_compute_window(req, scheduler_output)
            compute_end = num_cached + compute_len

            bounds_tensor = processed.get("image_bound")
            has_images = bounds_tensor is not None and len(bounds_tensor) > 0
            if has_images:
                bounds = torch.as_tensor(bounds_tensor, dtype=torch.int64).reshape(-1, 2)
                raw_pixels = processed.get("pixel_values")
                raw_positions = processed.get(
                    "image_position_ids", processed.get("pixel_position_ids")
                )
                if raw_pixels is None or raw_positions is None:
                    raise RuntimeError(
                        "Gemma 4 unified image input requires pixel_values and image_position_ids"
                    )
                pixels = torch.as_tensor(raw_pixels)
                positions = torch.as_tensor(raw_positions, dtype=torch.int64)
                if pixels.ndim == 2:
                    pixels = pixels.unsqueeze(0)
                if positions.ndim == 2:
                    positions = positions.unsqueeze(0)
                if pixels.shape[0] != bounds.shape[0] or positions.shape[0] != bounds.shape[0]:
                    raise RuntimeError("Gemma 4 unified image input count mismatch")
                for image_idx in range(bounds.shape[0]):
                    start = int(bounds[image_idx, 0].item())
                    end = int(bounds[image_idx, 1].item())
                    if start < 0 or end <= start:
                        raise RuntimeError("Gemma 4 unified invalid image_bound")
                    if end <= num_cached:
                        continue
                    if start < num_cached:
                        raise RuntimeError(
                            "Gemma 4 unified does not support partially cached image spans"
                        )
                    if start >= compute_end:
                        continue
                    if end > compute_end:
                        raise RuntimeError(
                            "Gemma 4 unified does not support chunked prefill splitting an image span"
                        )
                    image_pos = positions[image_idx]
                    valid = (image_pos != -1).all(dim=-1)
                    selected_pos = image_pos[valid].to(torch.int64).contiguous()
                    selected_pixels = pixels[image_idx][valid]
                    if self.pixel_values_dtype is not None:
                        selected_pixels = selected_pixels.to(self.pixel_values_dtype)
                    if selected_pos.shape[0] != end - start:
                        raise RuntimeError(
                            "Gemma 4 unified valid image patches do not match placeholder span"
                        )
                    pixel_values.append(selected_pixels.contiguous())
                    image_position_ids.append(selected_pos)
                    image_bound.append(
                        torch.tensor(
                            [start - num_cached, end - num_cached], dtype=torch.int64
                        )
                    )
                    image_req_ids.append(req_id)

            audio_bounds_tensor = processed.get("audio_bound")
            has_audios = audio_bounds_tensor is not None and len(audio_bounds_tensor) > 0
            if has_audios:
                audio_bounds = torch.as_tensor(
                    audio_bounds_tensor, dtype=torch.int64
                ).reshape(-1, 2)
                raw_features = processed.get("input_features")
                raw_mask = processed.get("input_features_mask")
                if raw_features is None or raw_mask is None:
                    raise RuntimeError(
                        "Gemma 4 unified audio input requires input_features and input_features_mask"
                    )
                features = torch.as_tensor(raw_features)
                feature_mask = torch.as_tensor(raw_mask).to(dtype=torch.bool)
                if features.ndim == 2:
                    features = features.unsqueeze(0)
                if feature_mask.ndim == 1:
                    feature_mask = feature_mask.unsqueeze(0)
                if features.ndim != 3:
                    raise RuntimeError(
                        "Gemma 4 unified input_features must have shape [num_audio, frames, dim]"
                    )
                if features.shape[0] != audio_bounds.shape[0] or feature_mask.shape[0] != audio_bounds.shape[0]:
                    raise RuntimeError("Gemma 4 unified audio input count mismatch")
                for audio_idx in range(audio_bounds.shape[0]):
                    start = int(audio_bounds[audio_idx, 0].item())
                    end = int(audio_bounds[audio_idx, 1].item())
                    if start < 0 or end <= start:
                        raise RuntimeError("Gemma 4 unified invalid audio_bound")
                    if end <= num_cached:
                        continue
                    if start < num_cached:
                        raise RuntimeError(
                            "Gemma 4 unified does not support partially cached audio spans"
                        )
                    if start >= compute_end:
                        continue
                    if end > compute_end:
                        raise RuntimeError(
                            "Gemma 4 unified does not support chunked prefill splitting an audio span"
                        )
                    valid_mask = feature_mask[audio_idx]
                    selected = features[audio_idx][valid_mask]
                    if selected.shape[0] != end - start:
                        raise RuntimeError(
                            "Gemma 4 unified valid audio frames do not match placeholder span"
                        )
                    if self.pixel_values_dtype is not None:
                        selected = selected.to(self.pixel_values_dtype)
                    input_features.append(selected.contiguous())
                    audio_bound.append(
                        torch.tensor(
                            [start - num_cached, end - num_cached], dtype=torch.int64
                        )
                    )
                    audio_req_ids.append(req_id)

        if pixel_values:
            model_inputs["pixel_values"] = [
                infinicore.from_torch(tensor) for tensor in pixel_values
            ]
            model_inputs["image_position_ids"] = [
                infinicore.from_torch(tensor) for tensor in image_position_ids
            ]
            model_inputs["image_bound"] = [
                infinicore.from_torch(tensor) for tensor in image_bound
            ]
            model_inputs["image_req_ids"] = image_req_ids
        if input_features:
            model_inputs["input_features"] = [
                infinicore.from_torch(tensor) for tensor in input_features
            ]
            model_inputs["audio_bound"] = [
                infinicore.from_torch(tensor) for tensor in audio_bound
            ]
            model_inputs["audio_req_ids"] = audio_req_ids

    @override
    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, video_ids=None, audio_ids=None, **kwargs
    ):
        if video_ids:
            raise NotImplementedError("Gemma 4 unified video input is not implemented")
        image_ids = image_ids or []
        audio_ids = audio_ids or []
        image_index = 0
        audio_index = 0
        result = []
        index = 0
        while index < len(prompt_token_ids):
            token = int(prompt_token_ids[index])
            if token == self.image_token_id:
                start = index
                while index < len(prompt_token_ids) and int(prompt_token_ids[index]) == self.image_token_id:
                    index += 1
                if image_index >= len(image_ids):
                    raise RuntimeError(
                        "Gemma 4 unified image token spans exceed image inputs"
                    )
                result.append(
                    {
                        "start_index": start,
                        "end_index": index - 1,
                        "identifier": image_ids[image_index],
                    }
                )
                image_index += 1
            elif token == self.audio_token_id:
                start = index
                while index < len(prompt_token_ids) and int(prompt_token_ids[index]) == self.audio_token_id:
                    index += 1
                if audio_index >= len(audio_ids):
                    raise RuntimeError(
                        "Gemma 4 unified audio token spans exceed audio inputs"
                    )
                result.append(
                    {
                        "start_index": start,
                        "end_index": index - 1,
                        "identifier": audio_ids[audio_index],
                    }
                )
                audio_index += 1
            else:
                index += 1
        if image_index != len(image_ids):
            raise RuntimeError(
                "Gemma 4 unified image token spans do not match image inputs"
            )
        if audio_index != len(audio_ids):
            raise RuntimeError(
                "Gemma 4 unified audio token spans do not match audio inputs"
            )
        return result
