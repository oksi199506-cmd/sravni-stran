from pathlib import Path
import pickle

import numpy as np
from sklearn.cluster import MiniBatchKMeans

ROOT = Path(__file__).resolve().parent
DESCRIPTORS_PATH = ROOT / "data" / "train_descriptors.npy"
MODEL_PATH = ROOT / "data" / "kmeans.pkl"
N_CLUSTERS = 1024


def main() -> None:
    if not DESCRIPTORS_PATH.is_file():
        raise FileNotFoundError(
            f"Нет {DESCRIPTORS_PATH}. Сначала запустите step1_prepare_descriptors.py."
        )
    descriptors = np.load(DESCRIPTORS_PATH).astype(np.float32, copy=False)
    if descriptors.ndim != 2 or descriptors.shape[1] != 128:
        raise ValueError("Ожидается массив SIFT-дескрипторов формы (N, 128).")
    if len(descriptors) < N_CLUSTERS:
        raise ValueError(
            f"Для {N_CLUSTERS} кластеров нужно не менее {N_CLUSTERS} дескрипторов; "
            f"получено {len(descriptors)}."
        )

    kmeans = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        batch_size=4096,
        n_init=3,
        max_iter=100,
        random_state=42,
    )
    kmeans.fit(descriptors)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(
            {"kmeans": kmeans, "n_clusters": N_CLUSTERS},
            model_file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"K-Means с {N_CLUSTERS} кластерами сохранён: {MODEL_PATH}")


if __name__ == "__main__":
    main()
