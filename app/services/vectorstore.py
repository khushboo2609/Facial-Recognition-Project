"""Vector index for face embeddings (512 numbers, unit length).

Search is by inner product, which equals cosine similarity for unit vectors.

  * default: exact search (FAISS flat index, or plain NumPy if FAISS is not
    installed). Always finds the true best match.
  * optional: set FACIALIQ_ANN_THRESHOLD=<n> to switch to an approximate FAISS
    HNSW graph once a gallery has at least n vectors. Searches take about a
    millisecond, but building the graph takes minutes and it can miss the true
    best match. Measure it on YOUR faces before using it (see DEPLOYMENT.md).

The index lives in memory and is rebuilt from the database when people
change; see gallery.py.
"""

import logging
import os

import numpy as np

try:  # FAISS is optional: without it a NumPy search is used.
    import faiss
except ImportError:  # pragma: no cover - depends on the computer
    faiss = None

logger = logging.getLogger("facialiq")

DIMENSION = 512
ANN_THRESHOLD = int(os.getenv("FACIALIQ_ANN_THRESHOLD", "0"))  # 0 = always exact


class VectorIndex:
    def __init__(self, matrix=None):
        if matrix is None:
            matrix = np.empty((0, DIMENSION), dtype=np.float32)

        matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != DIMENSION:
            raise ValueError(f"Expected vectors of length {DIMENSION}.")

        self.size = len(matrix)
        self.kind = "numpy"
        self._matrix = matrix
        self._index = None

        if faiss is not None and self.size > 0:
            if ANN_THRESHOLD > 0 and self.size >= ANN_THRESHOLD:
                index = faiss.IndexHNSWFlat(DIMENSION, 32, faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efConstruction = 200
                index.hnsw.efSearch = 256
                self.kind = "faiss-hnsw"
            else:
                index = faiss.IndexFlatIP(DIMENSION)
                self.kind = "faiss-flat"
            index.add(matrix)
            self._index = index
            self._matrix = None  # FAISS keeps its own copy

    def search(self, vector, k=5):
        """Best k matches as [(position, similarity), ...], best first."""
        if self.size == 0:
            return []

        k = min(k, self.size)
        query = np.ascontiguousarray(vector, dtype=np.float32).reshape(1, DIMENSION)

        if self._index is not None:
            scores, positions = self._index.search(query, k)
            return [
                (int(p), float(s))
                for p, s in zip(positions[0], scores[0])
                if p >= 0
            ]

        scores = self._matrix @ query[0]
        top = np.argpartition(-scores, k - 1)[:k] if k < self.size else np.arange(self.size)
        top = top[np.argsort(-scores[top])]
        return [(int(p), float(scores[p])) for p in top]
