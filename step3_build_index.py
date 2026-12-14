import argparse
import csv
import json
from pathlib import Path

from tqdm import tqdm

from simsearch.encoder import BoWEncoder

ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGES = ROOT / "data" / "VOCdevkit" / "VOC2012" / "JPEGImages"
MODEL_PATH = ROOT / "data" / "kmeans.pkl"
OUTPUT = ROOT / "data" / "db.csv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Построение CSV-индекса изображений.")
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    args = parser.parse_args()

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Нет {MODEL_PATH}. Сначала обучите модель: python step2_train_kmeans.py."
        )
    files = sorted(
        path for path in args.images.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"Не найдены изображения в {args.images}.")

    encoder = BoWEncoder(MODEL_PATH)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    indexed = 0
    with OUTPUT.open("w", encoding="utf-8", newline="") as database:
        writer = csv.DictWriter(database, fieldnames=["id", "path", "vector"])
        writer.writeheader()
        for image_id, image_path in enumerate(tqdm(files, desc="Индексация")):
            vector = encoder.encode(image_path)
            if not vector.any():
                continue
            try:
                relative_path = image_path.resolve().relative_to(ROOT).as_posix()
            except ValueError:
                relative_path = image_path.resolve().as_posix()
            writer.writerow(
                {
                    "id": image_id,
                    "path": relative_path,
                    "vector": json.dumps(vector.tolist()),
                }
            )
            indexed += 1

    if indexed == 0:
        OUTPUT.unlink(missing_ok=True)
        raise RuntimeError("Индекс пуст: ни на одном изображении не обнаружены SIFT-точки.")
    print(f"Сохранено изображений: {indexed} -> {OUTPUT}")


if __name__ == "__main__":
    main()
