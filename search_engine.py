from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

logger = logging.getLogger(__name__)


def l2_normalize(x: np.ndarray, axis: int = 1, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


@dataclass(frozen=True)
class FaceRecord:
    """
    Metadata for one face embedding stored in the FAISS index.
    The embedding itself lives in the parallel embeddings matrix (same order as records list).
    """

    record_id: int
    image_rel_path: str  # relative to static/ (e.g. "album/photo.jpg")
    image_width: int
    image_height: int
    face_box_xyxy: Tuple[float, float, float, float]
    face_probability: float
    file_mtime: float
    file_size: int


@dataclass(frozen=True)
class SearchResult:
    image_rel_path: str
    best_similarity: float
    best_face_box_xyxy: Tuple[float, float, float, float]
    image_width: int
    image_height: int
    matched_face_probability: float


class PCAProjector:
    """
    Computes a PCA projection matrix to map 512D embeddings -> 128D embeddings,
    without external dependencies (uses covariance + eigen decomposition).
    """

    def __init__(self, in_dim: int = 512, out_dim: int = 128) -> None:
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.mean_: Optional[np.ndarray] = None  # shape (in_dim,)
        self.components_: Optional[np.ndarray] = None  # shape (in_dim, out_dim)

    @property
    def is_fitted(self) -> bool:
        return self.mean_ is not None and self.components_ is not None

    def fit(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.in_dim:
            raise ValueError(f"Expected (N, {self.in_dim}) input, got {x.shape}")

        n = x.shape[0]
        mean = x.mean(axis=0)
        xc = x - mean

        if n < 2:
            # Degenerate case: no meaningful PCA possible.
            components = np.eye(self.in_dim, self.out_dim, dtype=np.float32)
            self.mean_ = mean.astype(np.float32, copy=False)
            self.components_ = components
            return

        # Covariance is small (512x512), eigen decomposition is fast and stable for this size.
        cov = (xc.T @ xc) / float(max(1, n - 1))
        eigvals, eigvecs = np.linalg.eigh(cov)  # ascending
        components = eigvecs[:, -self.out_dim :].astype(np.float32, copy=False)

        # Ensure deterministic sign for components (optional but helps reproducibility).
        signs = np.sign(components[0, :])
        signs[signs == 0] = 1.0
        components *= signs

        self.mean_ = mean.astype(np.float32, copy=False)
        self.components_ = components

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("PCAProjector is not fitted.")
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != self.in_dim:
            raise ValueError(f"Expected (N, {self.in_dim}) input, got {x.shape}")

        xc = x - self.mean_.reshape(1, -1)
        z = xc @ self.components_
        return z.astype(np.float32, copy=False)

    def save(self, path: Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("PCAProjector is not fitted.")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, mean=self.mean_, components=self.components_, in_dim=self.in_dim, out_dim=self.out_dim)

    @classmethod
    def load(cls, path: Path) -> "PCAProjector":
        data = np.load(path, allow_pickle=False)
        in_dim = int(data["in_dim"])
        out_dim = int(data["out_dim"])
        proj = cls(in_dim=in_dim, out_dim=out_dim)
        proj.mean_ = data["mean"].astype(np.float32, copy=False)
        proj.components_ = data["components"].astype(np.float32, copy=False)
        return proj


class FaceFaissIndex:
    """
    Disk-backed face embedding store:
    - `embeddings.pkl` stores metadata + embeddings matrix (float32, NxD)
    - `faiss.index` stores FAISS index for fast startup/search
    - `pca_128.npz` stores PCA projection used for 128D vectors
    """

    def __init__(
        self,
        embeddings_pkl_path: Path,
        faiss_index_path: Path,
        pca_path: Path,
        dim: int = 128,
        metric: str = "cosine",
    ) -> None:
        self.embeddings_pkl_path = embeddings_pkl_path
        self.faiss_index_path = faiss_index_path
        self.pca_path = pca_path
        self.dim = int(dim)
        self.metric = metric

        self.records: List[FaceRecord] = []
        # Stored both as 512D (raw FaceNet output) and 128D (PCA-projected) for:
        # - fast re-indexing / PCA recompute without rescanning images
        # - consistent query projection to 128D
        self.embeddings512: np.ndarray = np.zeros((0, 512), dtype=np.float32)
        self.embeddings: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)
        self.projector: Optional[PCAProjector] = None
        self.index: Optional[faiss.Index] = None

        # rel_path -> (mtime, size)
        self.image_fingerprints: Dict[str, Tuple[float, int]] = {}

    def _make_index(self) -> faiss.Index:
        if self.metric == "cosine":
            return faiss.IndexFlatIP(self.dim)
        if self.metric == "euclidean":
            return faiss.IndexFlatL2(self.dim)
        raise ValueError("metric must be 'cosine' or 'euclidean'")

    def is_ready(self) -> bool:
        return self.index is not None and self.projector is not None and self.embeddings.shape[0] == len(self.records)

    def rebuild_faiss(self) -> None:
        idx = self._make_index()
        if self.embeddings.shape[0] > 0:
            idx.add(self.embeddings)
        self.index = idx

    def save(self) -> None:
        self.embeddings_pkl_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "version": 1,
            "created_at": datetime.utcnow().isoformat() + "Z",
            "dim": self.dim,
            "metric": self.metric,
            "records": self.records,
            "embeddings512": self.embeddings512,
            "embeddings": self.embeddings,
            "image_fingerprints": self.image_fingerprints,
        }
        with self.embeddings_pkl_path.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

        if self.projector is not None and self.projector.is_fitted:
            self.projector.save(self.pca_path)

        if self.index is None:
            self.rebuild_faiss()
        if self.index is not None:
            faiss.write_index(self.index, str(self.faiss_index_path))

    def load(self) -> bool:
        if not self.embeddings_pkl_path.exists():
            return False

        with self.embeddings_pkl_path.open("rb") as f:
            payload = pickle.load(f)

        if int(payload.get("version", 0)) != 1:
            raise RuntimeError("Unsupported embeddings store version.")

        self.dim = int(payload["dim"])
        self.metric = str(payload.get("metric", "cosine"))
        self.records = list(payload["records"])
        self.embeddings512 = np.asarray(payload.get("embeddings512", np.zeros((0, 512), dtype=np.float32)), dtype=np.float32)
        self.embeddings = np.asarray(payload["embeddings"], dtype=np.float32)
        self.image_fingerprints = dict(payload.get("image_fingerprints", {}))

        if self.embeddings512.ndim != 2 or self.embeddings512.shape[1] != 512:
            raise RuntimeError(f"embeddings512 matrix shape mismatch: {self.embeddings512.shape}")
        if self.embeddings.ndim != 2 or self.embeddings.shape[1] != self.dim:
            raise RuntimeError(f"Embeddings matrix shape mismatch: {self.embeddings.shape}")
        if self.embeddings.shape[0] != len(self.records):
            raise RuntimeError("Embeddings/records count mismatch.")
        if self.embeddings512.shape[0] not in (0, len(self.records)):
            raise RuntimeError("embeddings512/records count mismatch.")

        if self.pca_path.exists():
            self.projector = PCAProjector.load(self.pca_path)

        # Load FAISS if possible; otherwise rebuild.
        try:
            if self.faiss_index_path.exists():
                self.index = faiss.read_index(str(self.faiss_index_path))
            else:
                self.index = None
        except Exception:
            logger.exception("Failed to load FAISS index; rebuilding.")
            self.index = None

        if self.index is None or self.index.d != self.dim:
            self.rebuild_faiss()

        return True

    def set_from_raw_512(
        self,
        records: List[FaceRecord],
        embeddings512: np.ndarray,
        image_fingerprints: Dict[str, Tuple[float, int]],
        projector_out_dim: int = 128,
    ) -> None:
        """
        Fits PCA on the dataset, projects to 128D, normalizes, and builds FAISS.
        """
        embeddings512 = np.asarray(embeddings512, dtype=np.float32)
        if embeddings512.ndim != 2 or embeddings512.shape[1] != 512:
            raise ValueError(f"Expected (N, 512) embeddings, got {embeddings512.shape}")
        if embeddings512.shape[0] != len(records):
            raise ValueError("Records/embeddings512 count mismatch.")

        projector = PCAProjector(in_dim=512, out_dim=int(projector_out_dim))
        projector.fit(embeddings512)

        emb128 = projector.transform(embeddings512)
        if self.metric == "cosine":
            emb128 = l2_normalize(emb128, axis=1)

        self.projector = projector
        self.records = records
        self.embeddings512 = embeddings512.astype(np.float32, copy=False)
        self.embeddings = emb128.astype(np.float32, copy=False)
        self.image_fingerprints = dict(image_fingerprints)
        self.rebuild_faiss()

    def project_query_512(self, emb512: np.ndarray) -> np.ndarray:
        """
        Projects a single 512D embedding into the index space (128D).
        """
        if self.projector is None or not self.projector.is_fitted:
            raise RuntimeError("Index projector not available. Run /scan-album first.")

        emb512 = np.asarray(emb512, dtype=np.float32).reshape(1, -1)
        emb128 = self.projector.transform(emb512)
        if self.metric == "cosine":
            emb128 = l2_normalize(emb128, axis=1)
        return emb128.astype(np.float32, copy=False)

    def search(
        self,
        query_vec: np.ndarray,
        top_k_faces: int = 200,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (scores, indices) for face-level matches.
        For cosine metric, scores are cosine similarity (inner product of normalized vectors).
        """
        if self.index is None:
            raise RuntimeError("FAISS index not initialized.")
        q = np.asarray(query_vec, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.shape[1] != self.dim:
            raise ValueError(f"Query dim mismatch: expected {self.dim}, got {q.shape[1]}")

        scores, idxs = self.index.search(q, int(top_k_faces))
        return scores[0], idxs[0]

    def search_grouped_by_image(
        self,
        query_vec_128: np.ndarray,
        threshold: float,
        top_k_faces: int = 400,
        top_k_images: int = 50,
    ) -> List[SearchResult]:
        scores, idxs = self.search(query_vec_128, top_k_faces=top_k_faces)

        best_by_image: Dict[str, SearchResult] = {}
        for score, ridx in zip(scores.tolist(), idxs.tolist()):
            if ridx < 0:
                continue
            if self.metric == "euclidean":
                # For L2, smaller is better. Convert to a similarity-like score for UI.
                # This is a monotonic transform; threshold semantics differ from cosine.
                similarity = float(1.0 / (1.0 + max(0.0, score)))
            else:
                similarity = float(score)

            if similarity < float(threshold):
                continue

            rec = self.records[int(ridx)]
            existing = best_by_image.get(rec.image_rel_path)
            if existing is None or similarity > existing.best_similarity:
                best_by_image[rec.image_rel_path] = SearchResult(
                    image_rel_path=rec.image_rel_path,
                    best_similarity=similarity,
                    best_face_box_xyxy=rec.face_box_xyxy,
                    image_width=rec.image_width,
                    image_height=rec.image_height,
                    matched_face_probability=float(rec.face_probability),
                )

        results = sorted(best_by_image.values(), key=lambda r: r.best_similarity, reverse=True)
        return results[: int(top_k_images)]

