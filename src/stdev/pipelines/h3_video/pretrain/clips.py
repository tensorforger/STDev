"""
CPU side of the H3 video pretrain data: vk-50k clip selection (AR8 benchmark clips held out), download and decode, a
random upscale mode, target shape and crop, the clean target frames and the input sequences of the mode (two 12 fps
phase sequences at half size for spatiotemporal / full size for temporal clips, one 24 fps sequence at half size for
spatial clips), each clean or corrupted (resize filter, per frame JPEG, low bitrate H.264; the tiny VAE variants are
applied on the encoder GPU).
"""

import io
import math
import os
import random
import subprocess
import tempfile
from pathlib import Path

import boto3
import cv2
import numpy as np
from botocore.config import Config
from PIL import Image

from stdev.pipelines.h3_video.pretrain.config import (
    CLIP_FRAMES,
    H264_CRF_MAX,
    H264_CRF_MIN,
    H264_PRESET,
    HELD_OUT_CLIPS,
    JPEG_QUALITY_MAX,
    JPEG_QUALITY_MIN,
    MIN_CROP_FRACTION,
    PHASE_ENCODE_FRAMES,
    PHASE_STARTS,
    RESIZE_VARIANTS,
    SELECTION_SEED,
    SOURCE_FPS,
    SOURCE_VARIANT_WEIGHTS,
    SOURCE_VARIANTS,
    TARGET_ENCODE_FRAMES,
    TARGET_FPS,
    UPSCALE_MODE_SHARES,
    VIDEO_BUCKET,
    VIDEO_KEY_PREFIX,
    VIDEO_SEED,
    ClipShape,
    clip_length_probabilities,
    draw_clip_shape,
)
from stdev.storage.environment import load_env_file


def build_s3_client() -> "boto3.client":
    load_env_file()
    return boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ["S3_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["S3_SECRET_ACCESS_KEY"],
        region_name="auto",
        config=Config(retries={"max_attempts": 8, "mode": "standard"}, connect_timeout=10, read_timeout=120),
    )


def list_clip_keys() -> tuple[list[str], list[str]]:
    """
    returns:
        training keys (shuffled with VIDEO_SEED), held out keys (the AR8 benchmark selection, in its order)
    """
    client = build_s3_client()
    keys: list[str] = []
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=VIDEO_BUCKET, Prefix=VIDEO_KEY_PREFIX):
        keys.extend(item["Key"] for item in page.get("Contents", []) if item["Key"].endswith(".mp4"))
    keys.sort()
    random.Random(SELECTION_SEED).shuffle(keys)
    held_out, training = keys[:HELD_OUT_CLIPS], keys[HELD_OUT_CLIPS:]
    random.Random(VIDEO_SEED).shuffle(training)
    return training, held_out


def download_clip(client: "boto3.client", key: str) -> np.ndarray | None:
    """
    returns:
        frames: [CLIP_FRAMES, 1024, 1024, 3], channel_order: RGB, dtype: uint8, or None if the clip is shorter
    """
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "clip.mp4"
        client.download_file(VIDEO_BUCKET, key, str(path))
        capture = cv2.VideoCapture(str(path))
        frames = []
        while len(frames) < CLIP_FRAMES:
            is_read, frame = capture.read()
            if not is_read:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        capture.release()
    return np.stack(frames) if len(frames) == CLIP_FRAMES else None


def draw_length_mode(generator: random.Random) -> str:
    probabilities = clip_length_probabilities()
    modes = list(probabilities)
    return generator.choices(modes, weights=[probabilities[mode] for mode in modes])[0]


def draw_crop(frame_height: int, frame_width: int, shape: ClipShape, generator: random.Random) -> tuple[int, ...]:
    """
    Crop of the target aspect with a scale factor >= 1 to the target size, fraction of the largest such crop in
    [MIN_CROP_FRACTION, 1] skewed towards 1.

    returns:
        top, left, crop_height, crop_width
    """
    aspect = shape.width / shape.height
    largest_height = min(frame_height, frame_width / aspect)
    fraction = 1.0 - (1.0 - MIN_CROP_FRACTION) * generator.random() ** 2
    crop_height = max(shape.height, fraction * largest_height)
    crop_width = min(frame_width, crop_height * aspect)
    crop_height, crop_width = round(min(frame_height, crop_width / aspect)), round(crop_width)
    top = generator.randint(0, frame_height - crop_height)
    left = generator.randint(0, frame_width - crop_width)
    return top, left, crop_height, crop_width


def resize_frames(frames: np.ndarray, width: int, height: int, variant: str = "clean") -> np.ndarray:
    """
    args:
        frames: [T, H, W, 3], channel_order: RGB, dtype: uint8
        variant: "clean" (INTER_AREA) or one of RESIZE_VARIANTS
    returns:
        frames: [T, height, width, 3], channel_order: RGB, dtype: uint8
    """
    if frames.shape[1:3] == (height, width):
        return np.ascontiguousarray(frames)
    output = np.empty((frames.shape[0], height, width, 3), dtype=np.uint8)
    for index, frame in enumerate(frames):
        if variant == "clean":
            output[index] = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        elif variant == "nearest":
            output[index] = cv2.resize(frame, (width, height), interpolation=cv2.INTER_NEAREST)
        elif variant == "bicubic":
            output[index] = cv2.resize(frame, (width, height), interpolation=cv2.INTER_CUBIC)
        elif variant == "lanczos":
            output[index] = np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.LANCZOS))
        elif variant == "antialias":
            output[index] = np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.BILINEAR))
        else:
            raise ValueError(f"Unknown resize variant {variant}")
    return output


def compress_jpeg(frames: np.ndarray, quality: int) -> np.ndarray:
    """
    args:
        frames: [T, H, W, 3], channel_order: RGB, dtype: uint8
    returns:
        frames: [T, H, W, 3], every frame JPEG compressed at `quality`
    """
    output = np.empty_like(frames)
    for index, frame in enumerate(frames):
        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format="JPEG", quality=quality)
        output[index] = np.asarray(Image.open(buffer).convert("RGB"))
    return output


def compress_h264(frames: np.ndarray, crf: int, fps: int = SOURCE_FPS) -> np.ndarray:
    """
    Round trip through libx264 (yuv420p, `fps`, preset H264_PRESET) at constant rate factor `crf`.

    args:
        frames: [T, H, W, 3], channel_order: RGB, dtype: uint8, H and W even
    returns:
        frames: [T, H, W, 3], decoded
    """
    count, height, width, _ = frames.shape
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "clip.mp4"
        encode_command = [
            "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", H264_PRESET, "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-threads", "1", str(path),
        ]  # fmt: skip
        subprocess.run(encode_command, input=frames.tobytes(), check=True)
        decode_command = [
            "ffmpeg", "-loglevel", "error", "-threads", "1", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]  # fmt: skip
        decoded = subprocess.run(decode_command, capture_output=True, check=True).stdout
    output = np.frombuffer(decoded, dtype=np.uint8).reshape(-1, height, width, 3)
    if output.shape[0] != count:
        raise RuntimeError(f"H.264 round trip returned {output.shape[0]} of {count} frames")
    return output.copy()


def draw_variant(generator: random.Random, upscale_mode: str = "spatiotemporal") -> str:
    """
    Input corruption variant; the temporal mode (full size input, no resize) draws from the non-resize variants.
    """
    names = [name for name in SOURCE_VARIANTS if upscale_mode != "temporal" or name not in RESIZE_VARIANTS]
    return generator.choices(names, weights=[SOURCE_VARIANT_WEIGHTS[name] for name in names])[0]


def draw_upscale_mode(generator: random.Random) -> str:
    modes = list(UPSCALE_MODE_SHARES)
    return generator.choices(modes, weights=[UPSCALE_MODE_SHARES[mode] for mode in modes])[0]


def make_source_sequence(
    crop_frames: np.ndarray, shape: ClipShape, variant: str, generator: random.Random, fps: int = SOURCE_FPS
) -> np.ndarray:
    """
    One input sequence of the clip at the source size of its mode (half the target size, full size for temporal).

    args:
        crop_frames: [T, h_crop, w_crop, 3], channel_order: RGB, dtype: uint8
        variant: name in SOURCE_VARIANTS (the tiny VAE variants return the clean input)
        fps: frame rate of the sequence (H.264 rate control)
    returns:
        frames: [T, H / s, W / s, 3] with s = shape.source_scale, channel_order: RGB, dtype: uint8
    """
    width, height = shape.width // shape.source_scale, shape.height // shape.source_scale
    if variant in RESIZE_VARIANTS:
        return resize_frames(crop_frames, width, height, variant)
    clean = resize_frames(crop_frames, width, height)
    if variant == "jpeg":
        quality = round(JPEG_QUALITY_MAX - (JPEG_QUALITY_MAX - JPEG_QUALITY_MIN) * generator.random() ** 2)
        return compress_jpeg(clean, quality)
    if variant == "h264":
        crf = round(H264_CRF_MIN + (H264_CRF_MAX - H264_CRF_MIN) * generator.random() ** 1.5)
        return compress_h264(clean, crf, fps)
    return clean


def prepare_clip(frames: np.ndarray, generator: random.Random, upscale_mode: str | None = None) -> dict:
    """
    args:
        frames: [CLIP_FRAMES, 1024, 1024, 3], channel_order: RGB, dtype: uint8
        upscale_mode: None = drawn by UPSCALE_MODE_SHARES
    returns:
        shape (ClipShape with its upscale mode), target ([TARGET_ENCODE_FRAMES, H, W, 3] uint8, frames 0..123),
        sources (spatiotemporal / temporal: one [PHASE_ENCODE_FRAMES, H / s, W / s, 3] uint8 array per phase in
        PHASE_STARTS, frames start, start + 2, ...; spatial: one [TARGET_ENCODE_FRAMES, H / 2, W / 2, 3] array of
        frames 0..123), variants (per source sequence)
    """
    upscale_mode = upscale_mode or draw_upscale_mode(generator)
    drawn = draw_clip_shape(generator, draw_length_mode(generator))
    shape = ClipShape(drawn.length_mode, drawn.height, drawn.width, upscale_mode)
    top, left, crop_height, crop_width = draw_crop(frames.shape[1], frames.shape[2], shape, generator)
    crop = frames[:, top : top + crop_height, left : left + crop_width]
    target = resize_frames(crop[:TARGET_ENCODE_FRAMES], shape.width, shape.height)
    sources, variants = [], []
    if upscale_mode == "spatial":
        variant = draw_variant(generator, upscale_mode)
        sources.append(make_source_sequence(crop[:TARGET_ENCODE_FRAMES], shape, variant, generator, TARGET_FPS))
        variants.append(variant)
    else:
        for phase_start in PHASE_STARTS:
            indices = phase_start + 2 * np.arange(PHASE_ENCODE_FRAMES)
            variant = draw_variant(generator, upscale_mode)
            sources.append(make_source_sequence(crop[indices], shape, variant, generator))
            variants.append(variant)
    return {"shape": shape, "target": target, "sources": sources, "variants": variants}


def window_layout(length_mode: str, upscale_mode: str = "spatiotemporal") -> list[tuple[int, int, int]]:
    """
    Windows of a clip in latent units: (target latent start, source sequence index, source latent start). Window k
    starts at pixel frame 17k. 12 fps modes: even k use phase 0 (frames 0, 2, ...), odd k phase 1 (frames 17, 19,
    ...); spatial: the single 24 fps sequence at the target latent position.
    """
    count = {"f39": 6, "f73": 4}[length_mode]
    if upscale_mode == "spatial":
        return [(5 * index, 0, 5 * index) for index in range(count)]
    return [(5 * index, index % 2, 5 * (index // 2)) for index in range(count)]


def check_layout() -> None:
    """
    The windows of both modes fit the encoded target (37 latents) and phase sequences (17 latents).
    """
    from stdev.pipelines.h3_video.pretrain.config import LENGTH_MODES

    target_latents = 2 + 5 * ((TARGET_ENCODE_FRAMES - 5) // 17)
    source_latents = 2 + 5 * ((PHASE_ENCODE_FRAMES - 5) // 17)
    for mode, (target_frames, source_frames) in LENGTH_MODES.items():
        target_length = 2 + 5 * ((target_frames - 5) // 17)
        source_length = 2 + 5 * ((source_frames - 5) // 17)
        for target_start, phase, source_start in window_layout(mode):  # 12 fps modes (spatial: = target windows)
            assert target_start + target_length <= target_latents, (mode, target_start)
            assert source_start + source_length <= source_latents, (mode, source_start)
            last_source_frame = PHASE_STARTS[phase] + 2 * (math.ceil(source_start / 5 * 17) + source_frames - 1)
            assert last_source_frame < CLIP_FRAMES, (mode, last_source_frame)
