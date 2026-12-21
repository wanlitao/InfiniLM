import base64
import binascii
import hashlib
import os
import tempfile
from io import BytesIO
from pathlib import Path
from typing import List, Union

from PIL import Image


def _load_image(image_url):
    if isinstance(image_url, str) and image_url.startswith("data:image/"):
        try:
            _, encoded = image_url.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data image URL.") from exc

        try:
            image_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 image data.") from exc

        image_id = f"data:image:{hashlib.sha256(image_data).hexdigest()}"
        return Image.open(BytesIO(image_data)).convert("RGB"), image_id

    return Image.open(image_url).convert("RGB"), image_url


def _load_audio(audio_source):
    """Return `(audio_source, identifier)` for path, URL or data URL audio."""
    if isinstance(audio_source, dict):
        audio_source = audio_source.get("url", audio_source.get("audio", audio_source))
    if not isinstance(audio_source, str):
        return audio_source, f"audio_object:{id(audio_source)}"
    if audio_source.startswith("data:audio/"):
        try:
            _, encoded = audio_source.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data audio URL.") from exc
        try:
            audio_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 audio data.") from exc
        audio_id = f"data:audio:{hashlib.sha256(audio_data).hexdigest()}"
        suffix = ".wav" if audio_source.startswith("data:audio/wav") else ".audio"
        handle, path = tempfile.mkstemp(prefix="infinilm_audio_", suffix=suffix)
        with os.fdopen(handle, "wb") as stream:
            stream.write(audio_data)
        return path, audio_id
    if os.path.exists(audio_source):
        digest = hashlib.sha256(Path(audio_source).read_bytes()).hexdigest()
        return audio_source, f"audio:sha256:{digest}"
    return audio_source, audio_source


def has_multimodal_inputs(messages: Union[List[dict], dict]) -> bool:
    """Check if the input messages contain any multimodal inputs."""
    if isinstance(messages, dict):
        messages = [messages]

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            return False

        for item in content:
            if item.get("type") in [
                "image_url",
                "video_url",
                "audio_url",
                "image",
                "audio",
                "input_audio",
            ]:
                return True

    return False


def resolve_multimodal_inputs(messages: Union[List[dict], dict]):
    """Get images, videos, audios from the messages."""
    if isinstance(messages, dict):
        messages = [messages]

    images = []
    image_urls = []
    videos = []
    video_urls = []
    audios = []
    audio_urls = []

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue

        for item in content:
            if item.get("type") == "text":
                pass
            elif item.get("type") == "image_url":
                image, image_id = _load_image(item["image_url"]["url"])
                images.append(image)
                image_urls.append(image_id)
            elif item.get("type") == "video_url":
                video = item["video_url"]["url"]
                videos.append(video)
                if isinstance(video, str):
                    video_urls.append(video)
                else:
                    video_urls.append(
                        f"predecoded_video:{len(video_urls)}:{len(video)}"
                    )
            elif item.get("type") in ("audio_url", "audio", "input_audio"):
                source = item.get(
                    "audio_url",
                    item.get("audio", item.get("input_audio", item.get("url", {}))),
                )
                audio, audio_id = _load_audio(source)
                audios.append(audio)
                audio_urls.append(audio_id)
            elif item.get("type") == "image":
                source = item.get("url", item.get("image", ""))
                image, image_id = _load_image(source)
                images.append(image)
                image_urls.append(image_id)
            else:  # TODO support other modalities
                raise NotImplementedError(
                    f"Unsupported multimodal content type: {item.get('type')}"
                )

    return {
        "images": images,
        "image_urls": image_urls,
        "videos": videos,
        "video_urls": video_urls,
        "audios": audios,
        "audio_urls": audio_urls,
    }
