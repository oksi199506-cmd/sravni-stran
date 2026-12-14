from pathlib import Path
import re
import tarfile
import urllib.request
import zipfile

DATA_DIR = Path("data")
COCO_URL = (
    "https://github.com/ultralytics/assets/releases/download/"
    "v0.0.0/coco128.zip"
)
VOC_URL = (
    "https://thor.robots.ox.ac.uk/pascal/VOC/voc2012/"
    "VOCtrainval_11-May-2012.tar"
)


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 0:
        return
    partial = destination.with_name(destination.name + ".part")
    offset = partial.stat().st_size if partial.is_file() else 0
    request = urllib.request.Request(url)
    if offset:
        request.add_header("Range", f"bytes={offset}-")
        print(f"Продолжаю загрузку с {offset / 1024**2:.1f} МиБ: {destination}")
    else:
        print(f"Загрузка {url} -> {destination}")

    with urllib.request.urlopen(request, timeout=60) as response:
        status = response.getcode()
        content_range = response.headers.get("Content-Range")
        total_size = None

        if offset and status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range or "")
            if match is None or int(match.group(1)) != offset:
                raise RuntimeError("Сервер вернул некорректный диапазон для докачки.")
            total_size = int(match.group(3))
            mode = "ab"
        elif status == 200:
            if offset:
                print("Сервер не поддержал докачку; загружаю архив заново.")
            offset = 0
            mode = "wb"
            content_length = response.headers.get("Content-Length")
            total_size = int(content_length) if content_length else None
        else:
            raise RuntimeError(f"Неожиданный HTTP-статус при загрузке: {status}")

        downloaded = offset
        last_reported = downloaded // (64 * 1024**2)
        with partial.open(mode) as output_file:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output_file.write(chunk)
                downloaded += len(chunk)
                report = downloaded // (64 * 1024**2)
                if report > last_reported:
                    total = f" из {total_size / 1024**2:.0f} МиБ" if total_size else ""
                    print(
                        f"\rЗагружено {downloaded / 1024**2:.0f} МиБ{total}",
                        end="",
                        flush=True,
                    )
                    last_reported = report
        if downloaded // (64 * 1024**2) > 0:
            print()

    if not partial.is_file() or partial.stat().st_size == 0:
        raise RuntimeError(f"Загружен пустой файл: {url}")
    if total_size is not None and partial.stat().st_size != total_size:
        raise RuntimeError(
            f"Загрузка неполная: {partial.stat().st_size} из {total_size} байт. "
            "Повторный запуск продолжит её."
        )
    partial.replace(destination)


def _safe_extract_zip(archive: Path, destination: Path) -> None:
    root = destination.resolve()
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Недопустимый путь в архиве: {member.filename}")
        source.extractall(destination)


def _safe_extract_tar(archive: Path, destination: Path) -> None:
    root = destination.resolve()
    with tarfile.open(archive) as source:
        for member in source.getmembers():
            target = (destination / member.name).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Недопустимый путь в архиве: {member.name}")
        source.extractall(destination)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    coco_images = DATA_DIR / "coco128" / "images" / "train2017"
    if not coco_images.is_dir():
        archive = DATA_DIR / "coco128.zip"
        _download(COCO_URL, archive)
        _safe_extract_zip(archive, DATA_DIR)
        archive.unlink()

    voc_images = DATA_DIR / "VOCdevkit" / "VOC2012" / "JPEGImages"
    if not voc_images.is_dir():
        archive = DATA_DIR / "VOCtrainval_11-May-2012.tar"
        _download(VOC_URL, archive)
        _safe_extract_tar(archive, DATA_DIR)
        archive.unlink()

    if not list(coco_images.glob("*.jpg")):
        raise FileNotFoundError(f"В каталоге COCO128 не найдены изображения: {coco_images}")
    if not list(voc_images.glob("*.jpg")):
        raise FileNotFoundError(f"В каталоге Pascal VOC не найдены изображения: {voc_images}")

    print(f"COCO128: {coco_images}")
    print(f"Pascal VOC: {voc_images}")


if __name__ == "__main__":
    main()
