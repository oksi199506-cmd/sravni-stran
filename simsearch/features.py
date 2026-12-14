from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

ImageInput = Union[str, Path, Image.Image, np.ndarray]


def _to_grayscale(image: ImageInput) -> np.ndarray:
    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")

    if isinstance(image, Image.Image):
        image = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    elif not isinstance(image, np.ndarray):
        raise TypeError("Ожидается путь, PIL.Image или numpy-массив RGB.")

    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        rgb = image[:, :, :3]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError(f"Неподдерживаемая форма изображения: {image.shape}")

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(gray)


def extract_descriptors(image: ImageInput) -> Optional[np.ndarray]:
    """Возвращает SIFT-дескрипторы формы (N, 128) или None, если точек нет."""
    if not hasattr(cv2, "SIFT_create"):
        raise RuntimeError(
            "Эта сборка OpenCV не содержит SIFT. "
            "Установите зависимости из requirements.txt."
        )

    gray = _to_grayscale(image)
    keypoints, descriptors = cv2.SIFT_create().detectAndCompute(gray, None)
    if not keypoints or descriptors is None or descriptors.size == 0:
        return None
    return descriptors.astype(np.float32, copy=False)
