"""2D PCA Vector Space Visualizer for live cross-lingual alignment inspection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA


class VectorMapProjector:
    """Projects 2048-d corpus & query vectors into 2D coordinates via PCA."""

    def __init__(self, corpus_vectors: np.ndarray, records: list[dict[str, Any]]) -> None:
        self.records = records
        n_samples = corpus_vectors.shape[0]
        self.pca = PCA(n_components=2, random_state=42)
        self.coords_2d = self.pca.fit_transform(corpus_vectors) if n_samples >= 2 else np.zeros((n_samples, 2))

    def project_with_query(
        self,
        query_text: str,
        query_vector: np.ndarray | None,
        top_ids: set[str],
    ) -> dict[str, Any]:
        """Return 2D coordinates for corpus points + current query point."""
        points = []
        for idx, rec in enumerate(self.records):
            points.append({
                "id": rec["id"],
                "title": rec["title"],
                "category": rec["category"],
                "x": round(float(self.coords_2d[idx, 0]), 4),
                "y": round(float(self.coords_2d[idx, 1]), 4),
                "is_top_match": rec["id"] in top_ids,
            })

        query_point = None
        if query_vector is not None and len(self.records) >= 2:
            q_2d = self.pca.transform(query_vector.reshape(1, -1))[0]
            query_point = {
                "label": query_text[:60],
                "x": round(float(q_2d[0]), 4),
                "y": round(float(q_2d[1]), 4),
            }

        return {"corpus_points": points, "query_point": query_point}
