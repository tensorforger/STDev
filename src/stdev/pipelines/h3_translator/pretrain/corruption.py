"""
Sample construction of the translator pretraining: a large random square crop (or, multi-resolution, a large crop of
random aspect and resolution), the clean target (INTER_AREA resize to the target size, encoded by the FLUX.2 VAE) and
the H3 encoder input, which is either the target itself or a corrupted variant (another resize filter from the crop,
or JPEG of the target).
"""

import io
import math
import random

import cv2
import numpy as np
from PIL import Image

from stdev.pipelines.h3_translator.pretrain.config import (
    JPEG_QUALITY_MAX,
    JPEG_QUALITY_MIN,
    MIN_CROP_FRACTION,
    MULTIRES_ASPECT_LIMITS,
    MULTIRES_MAX_AREA,
    MULTIRES_MAX_SIDE,
    MULTIRES_MIN_AREA,
    MULTIRES_MIN_SIDE,
    MULTIRES_SIDE_MULTIPLE,
    MULTIRES_SOURCE_ASPECT_JITTER,
    MULTIRES_SOURCE_ASPECT_PROBABILITY,
    SOURCE_VARIANT_WEIGHTS,
    SOURCE_VARIANTS,
)

RESIZE_VARIANTS = ("nearest", "antialias", "bicubic", "lanczos")


def draw_variant(generator: random.Random) -> str:
    return generator.choices(SOURCE_VARIANTS, weights=[SOURCE_VARIANT_WEIGHTS[name] for name in SOURCE_VARIANTS])[0]


def draw_jpeg_quality(generator: random.Random) -> int:
    """
    Quality skewed towards JPEG_QUALITY_MAX (almost invisible); JPEG_QUALITY_MIN is the rare extreme.
    """
    return round(JPEG_QUALITY_MAX - (JPEG_QUALITY_MAX - JPEG_QUALITY_MIN) * generator.random() ** 2)


def large_square_crop_region(image: np.ndarray, side: int, generator: random.Random) -> np.ndarray:
    """
    Random square crop without resizing, crop side = max(side, fraction * short side) with fraction in
    [MIN_CROP_FRACTION, 1] skewed towards 1.

    args:
        image: [H, W, 3], dtype: uint8, short side >= side
    returns:
        crop: [S, S, 3], S >= side, dtype: uint8
    """
    height, width = image.shape[:2]
    short_side = min(height, width)
    fraction = 1.0 - (1.0 - MIN_CROP_FRACTION) * generator.random() ** 2
    crop_side = min(short_side, max(side, round(fraction * short_side)))
    top = generator.randint(0, height - crop_side)
    left = generator.randint(0, width - crop_side)
    return np.ascontiguousarray(image[top : top + crop_side, left : left + crop_side])


def resize_with_variant(crop: np.ndarray, size: tuple[int, int], variant: str) -> np.ndarray:
    """
    args:
        crop: [H, W, 3], channel_order: RGB, dtype: uint8
        size: (width, height) of the result
    returns:
        image: [height, width, 3], channel_order: RGB, dtype: uint8
    """
    if variant == "nearest":
        return cv2.resize(crop, size, interpolation=cv2.INTER_NEAREST)
    if variant == "bicubic":
        return cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC)
    if variant == "lanczos":
        return np.asarray(Image.fromarray(crop).resize(size, Image.Resampling.LANCZOS))
    if variant == "antialias":
        return np.asarray(Image.fromarray(crop).resize(size, Image.Resampling.BILINEAR))
    raise ValueError(f"Unknown resize variant {variant}")


def compress_jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    """
    args:
        image: [S, S, 3], channel_order: RGB, dtype: uint8
    returns:
        image: [S, S, 3], channel_order: RGB, dtype: uint8
    """
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    return np.asarray(Image.open(buffer).convert("RGB"))


def make_pair(image: np.ndarray, side: int, generator: random.Random) -> tuple[np.ndarray, np.ndarray, str]:
    """
    args:
        image: [H, W, 3], channel_order: RGB, dtype: uint8, short side >= side
    returns:
        target: [side, side, 3], channel_order: RGB, dtype: uint8, clean
        source: [side, side, 3], channel_order: RGB, dtype: uint8, H3 encoder input
        variant: name in SOURCE_VARIANTS actually applied
    """
    crop = large_square_crop_region(image, side, generator)
    needs_resize = crop.shape[0] != side
    target = cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA) if needs_resize else crop
    variant = draw_variant(generator)
    if variant == "jpeg":
        return target, compress_jpeg(target, draw_jpeg_quality(generator)), variant
    if variant in RESIZE_VARIANTS and needs_resize:
        return target, resize_with_variant(crop, (side, side), variant), variant
    return target, target, "clean"


def draw_target_size(image_width: int, image_height: int, generator: random.Random) -> tuple[int, int]:
    """
    Random target size of the multi-resolution data: log-uniform area, aspect of the source image (jittered) or
    log-uniform, sides clamped to [MULTIRES_MIN_SIDE, MULTIRES_MAX_SIDE], shrunk to fit the source image, multiples of
    MULTIRES_SIDE_MULTIPLE.

    args:
        image_width, image_height: source image size, both >= MULTIRES_MIN_SIDE
    returns:
        (width, height): target size in pixels
    """
    area = math.exp(generator.uniform(math.log(MULTIRES_MIN_AREA), math.log(MULTIRES_MAX_AREA)))
    if generator.random() < MULTIRES_SOURCE_ASPECT_PROBABILITY:
        aspect = image_width / image_height * generator.uniform(*MULTIRES_SOURCE_ASPECT_JITTER)
    else:
        aspect = math.exp(generator.uniform(math.log(MULTIRES_ASPECT_LIMITS[0]), math.log(MULTIRES_ASPECT_LIMITS[1])))
    width = min(max(math.sqrt(area * aspect), MULTIRES_MIN_SIDE), MULTIRES_MAX_SIDE)
    height = min(max(area / width, MULTIRES_MIN_SIDE), MULTIRES_MAX_SIDE)
    fit_scale = min(1.0, image_width / width, image_height / height)
    multiple = MULTIRES_SIDE_MULTIPLE
    width = max(MULTIRES_MIN_SIDE, math.floor(width * fit_scale / multiple) * multiple)
    height = max(MULTIRES_MIN_SIDE, math.floor(height * fit_scale / multiple) * multiple)
    while width * height > MULTIRES_MAX_AREA:
        if width >= height:
            width -= multiple
        else:
            height -= multiple
    return width, height


def large_crop_region(image: np.ndarray, width: int, height: int, generator: random.Random) -> np.ndarray:
    """
    Random crop of the target aspect without resizing: the largest rectangle of that aspect in the image scaled by a
    fraction in [MIN_CROP_FRACTION, 1] skewed towards 1, at least the target size.

    args:
        image: [H, W, 3], dtype: uint8, H >= height, W >= width
    returns:
        crop: [h, w, 3], h >= height, w >= width, w / h ~ width / height, dtype: uint8
    """
    image_height, image_width = image.shape[:2]
    scale = min(image_width / width, image_height / height)
    fraction = 1.0 - (1.0 - MIN_CROP_FRACTION) * generator.random() ** 2
    crop_scale = max(1.0, fraction * scale)
    crop_width = min(image_width, max(width, round(width * crop_scale)))
    crop_height = min(image_height, max(height, round(height * crop_scale)))
    top = generator.randint(0, image_height - crop_height)
    left = generator.randint(0, image_width - crop_width)
    return np.ascontiguousarray(image[top : top + crop_height, left : left + crop_width])


def make_multires_pair(image: np.ndarray, generator: random.Random) -> tuple[np.ndarray, np.ndarray, str]:
    """
    args:
        image: [H, W, 3], channel_order: RGB, dtype: uint8, short side >= MULTIRES_MIN_SIDE
    returns:
        target: [h, w, 3], channel_order: RGB, dtype: uint8, clean, sides multiples of MULTIRES_SIDE_MULTIPLE
        source: [h, w, 3], channel_order: RGB, dtype: uint8, H3 encoder input
        variant: name in SOURCE_VARIANTS actually applied
    """
    image_height, image_width = image.shape[:2]
    width, height = draw_target_size(image_width, image_height, generator)
    crop = large_crop_region(image, width, height, generator)
    needs_resize = crop.shape[:2] != (height, width)
    target = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA) if needs_resize else crop
    variant = draw_variant(generator)
    if variant == "jpeg":
        return target, compress_jpeg(target, draw_jpeg_quality(generator)), variant
    if variant in RESIZE_VARIANTS and needs_resize:
        return target, resize_with_variant(crop, (width, height), variant), variant
    return target, target, "clean"
