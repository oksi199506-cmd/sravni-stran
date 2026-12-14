import argparse
from pathlib import Path
import random

import numpy as np
from tqdm import tqdm

from simsearch.features import extract_descriptors

ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGES = ROOT / "data" / "coco128" / "images" / "train2017"
OUTPUT = ROOT / "data" / "train_descriptors.npy"
MAX_IMAGES = 200
MAX_DESCRIPTORS = 200_000
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Сбор SIFT-дескрипторов COCO128.")
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--max-images", type=int, default=MAX_IMAGES)
    parser.add_argument("--max-descriptors", type=int, default=MAX_DESCRIPTORS)
    args = parser.parse_args()
    if args.max_images < 1 or args.max_descriptors < 1:
        parser.error("--max-images и --max-descriptors должны быть положительными.")

    if not args.images.is_dir():
        raise FileNotFoundError(
            f"Не найден COCO128: {args.images}. Сначала выполните ячейку `%run download_data.py` "
            "в этой же сессии Google Colab."
        )

    files = sorted(
        path for path in args.images.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"В каталоге {args.images} нет изображений. Повторно выполните загрузку COCO128 в текущей сессии Colab.")
    if len(files) > args.max_images:
        files = random.Random(42).sample(files, args.max_images)

    descriptors = []
    for path in tqdm(files, desc="Извлечение SIFT"):
        result = extract_descriptors(path)
        if result is not None:
            descriptors.append(result)
    if not descriptors:
        raise RuntimeError("На изображениях не удалось обнаружить SIFT-дескрипторы.")

    all_descriptors = np.vstack(descriptors)
    print(f"Извлечено дескрипторов: {len(all_descriptors)}")
    if len(all_descriptors) > args.max_descriptors:
        indices = np.random.default_rng(42).choice(
            len(all_descriptors), args.max_descriptors, replace=False
        )
        all_descriptors = all_descriptors[indices]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT, all_descriptors.astype(np.float32, copy=False))
    print(f"Сохранено {all_descriptors.shape} -> {OUTPUT}")


if __name__ == "__main__":
    main()
