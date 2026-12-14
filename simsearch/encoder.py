from pathlib import Path
import pickle
from typing import Union

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from .features import ImageInput, extract_descriptors


class BoWEncoder:
    def __init__(self, kmeans_path: Union[str, Path]) -> None:
        with Path(kmeans_path).open("rb") as model_file:
            model_data = pickle.load(model_file)

        self.kmeans: MiniBatchKMeans = model_data["kmeans"]
        self.n_clusters: int = int(model_data["n_clusters"])
        if self.kmeans.n_clusters != self.n_clusters:
            raise ValueError("Размер модели K-Means не совпадает с n_clusters.")

    def encode(self, image: ImageInput) -> np.ndarray:
        """Кодирует изображение в нормированную L1 BoW-гистограмму."""
        descriptors = extract_descriptors(image)
        histogram = np.zeros(self.n_clusters, dtype=np.float32)
        if descriptors is None:
            return histogram

        labels = self.kmeans.predict(descriptors)
        histogram = np.bincount(labels, minlength=self.n_clusters).astype(np.float32)
        total = float(histogram.sum())
        if total:
            histogram /= total
        return histogram
