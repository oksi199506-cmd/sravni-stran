import csv
import json
from pathlib import Path
from typing import Dict, List, Union

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .encoder import BoWEncoder
from .features import ImageInput


class SearchEngine:
    def __init__(
        self,
        db_csv: Union[str, Path],
        kmeans_path: Union[str, Path],
        root_dir: Union[str, Path] = ".",
    ) -> None:
        self.encoder = BoWEncoder(kmeans_path)
        self.root_dir = Path(root_dir).resolve()
        self.paths: List[str] = []
        vectors: List[np.ndarray] = []

        with Path(db_csv).open("r", encoding="utf-8", newline="") as database:
            reader = csv.DictReader(database)
            required = {"id", "path", "vector"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError("CSV должен содержать колонки id, path и vector.")
            for row in reader:
                vector = np.asarray(json.loads(row["vector"]), dtype=np.float32)
                if vector.shape != (self.encoder.n_clusters,):
                    raise ValueError(f"Некорректная размерность вектора для id={row['id']}.")
                if not np.isfinite(vector).all():
                    raise ValueError(f"Вектор для id={row['id']} содержит некорректные значения.")
                self.paths.append(row["path"])
                vectors.append(vector)

        if not vectors:
            raise ValueError("Поисковая база пуста.")

        self.vectors = np.vstack(vectors)
        self.neighbors = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=-1)
        self.neighbors.fit(self.vectors)

    def search(self, image: ImageInput, k: int = 5) -> List[Dict[str, Union[str, float]]]:
        if k < 1:
            raise ValueError("Параметр k должен быть положительным.")
        query = self.encoder.encode(image)
        if not np.any(query):
            return []

        count = min(k, len(self.paths))
        distances, indices = self.neighbors.kneighbors(
            query.reshape(1, -1), n_neighbors=count
        )
        results: List[Dict[str, Union[str, float]]] = []
        for distance, index in zip(distances[0], indices[0]):
            results.append(
                {
                    "path": str((self.root_dir / self.paths[index]).resolve()),
                    "distance": float(distance),
                    "similarity": float(1.0 - distance),
                }
            )
        return results
