from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from facenet_model import FaceNetEmbedder
from search_engine import FaceFaissIndex, FaceRecord

logger = logging.getLogger(__name__)


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class ScanSummary:
    images_total: int
    images_scanned: int
    images_skipped: int
    faces_indexed: int
    faces_reused: int
    elapsed_seconds: float


def iter_album_images(album_dir: Path) -> List[Path]:
    paths: List[Path] = []
    if not album_dir.exists():
        return paths
    for p in album_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            paths.append(p)
    paths.sort()
    return paths


def fingerprint_for_file(path: Path) -> Tuple[float, int]:
    st = path.stat()
    return float(st.st_mtime), int(st.st_size)


def _build_existing_cache(index: FaceFaissIndex) -> Dict[str, List[Tuple[FaceRecord, np.ndarray]]]:
    """
    Builds rel_path -> list[(record, emb512)] mapping.
    Requires index.embeddings512 to align with index.records order.
    """
    cache: Dict[str, List[Tuple[FaceRecord, np.ndarray]]] = {}
    if index.embeddings512.shape[0] != len(index.records):
        return cache

    for rec, emb512 in zip(index.records, index.embeddings512):
        cache.setdefault(rec.image_rel_path, []).append((rec, emb512))
    return cache


def scan_album(
    *,
    static_dir: Path,
    album_dir: Path,
    embedder: FaceNetEmbedder,
    index: FaceFaissIndex,
    force: bool = False,
) -> ScanSummary:
    """
    Scans `album_dir` for images, detects faces, generates embeddings, and rebuilds FAISS.

    - Reuses existing stored embeddings when file fingerprint matches (mtime + size), unless force=True.
    - Always rebuilds PCA(512->128) + FAISS index after collecting the full dataset embeddings.
    """
    t0 = time.time()
    album_dir = album_dir.resolve()
    static_dir = static_dir.resolve()

    image_paths = iter_album_images(album_dir)
    images_total = len(image_paths)

    existing_cache = _build_existing_cache(index)
    existing_fps = dict(index.image_fingerprints)

    new_records: List[FaceRecord] = []
    new_emb512: List[np.ndarray] = []
    new_fps: Dict[str, Tuple[float, int]] = {}

    images_scanned = 0
    images_skipped = 0
    faces_reused = 0

    for img_path in image_paths:
        try:
            mtime, size = fingerprint_for_file(img_path)
        except Exception:
            logger.exception("Failed to stat file: %s", img_path)
            continue

        rel_to_album = img_path.relative_to(album_dir).as_posix()
        image_rel_path = f"album/{rel_to_album}"
        new_fps[image_rel_path] = (mtime, size)

        if not force and existing_fps.get(image_rel_path) == (mtime, size):
            cached = existing_cache.get(image_rel_path)
            if cached:
                images_skipped += 1
                for rec, emb in cached:
                    rid = len(new_records)
                    new_records.append(
                        FaceRecord(
                            record_id=rid,
                            image_rel_path=rec.image_rel_path,
                            image_width=int(rec.image_width),
                            image_height=int(rec.image_height),
                            face_box_xyxy=tuple(float(x) for x in rec.face_box_xyxy),
                            face_probability=float(rec.face_probability),
                            file_mtime=mtime,
                            file_size=size,
                        )
                    )
                    new_emb512.append(np.asarray(emb, dtype=np.float32))
                    faces_reused += 1
                continue
            # If we have no cached faces (e.g. previously no embeddings512), fall through to rescan.

        images_scanned += 1
        try:
            with Image.open(img_path) as img:
                img = img.copy()  # ensure underlying file can close promptly
        except Exception:
            logger.exception("Failed to open image: %s", img_path)
            continue

        width, height = img.size
        dets = embedder.detect_faces(img)
        if not dets:
            continue

        emb512 = embedder.embed_faces([d.face_tensor for d in dets])
        if emb512.shape[0] != len(dets):
            logger.warning("Embedding count mismatch for %s", img_path)
            continue

        for d, e in zip(dets, emb512):
            rid = len(new_records)
            new_records.append(
                FaceRecord(
                    record_id=rid,
                    image_rel_path=image_rel_path,
                    image_width=int(width),
                    image_height=int(height),
                    face_box_xyxy=tuple(float(x) for x in d.box_xyxy),
                    face_probability=float(d.probability),
                    file_mtime=mtime,
                    file_size=size,
                )
            )
            new_emb512.append(np.asarray(e, dtype=np.float32))

    emb512_matrix = np.stack(new_emb512, axis=0).astype(np.float32, copy=False) if new_emb512 else np.zeros((0, 512), dtype=np.float32)
    index.set_from_raw_512(new_records, emb512_matrix, new_fps, projector_out_dim=index.dim)
    index.save()

    elapsed = time.time() - t0
    return ScanSummary(
        images_total=images_total,
        images_scanned=images_scanned,
        images_skipped=images_skipped,
        faces_indexed=len(new_records),
        faces_reused=faces_reused,
        elapsed_seconds=float(elapsed),
    )

