from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from threading import Event, Lock, RLock, Thread
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request

from facenet_model import FaceNetEmbedder
from scan_album import SUPPORTED_EXTS, scan_album
from search_engine import FaceFaissIndex


APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
ALBUM_DIR = STATIC_DIR / "album"
EMBEDDINGS_DIR = STATIC_DIR / "embeddings"

EMBEDDINGS_PKL = EMBEDDINGS_DIR / "embeddings.pkl"
FAISS_INDEX = EMBEDDINGS_DIR / "faiss.index"
PCA_128 = EMBEDDINGS_DIR / "pca_128.npz"
LOG_FILE = EMBEDDINGS_DIR / "app.log"
WEDDING_BG_IMAGE = Path(
    r"C:\Users\Divakar\.cursor\projects\d-Photosmatch\assets\c__Users_Divakar_AppData_Roaming_Cursor_User_workspaceStorage_221a37000e0502ff27b0758ecb0059cd_images_Pink_Beige_Watercolor_Flowers_Background_Instagram_Story-d90cc15c-801d-40bb-b7d1-9cb3c18a64b2.png"
)
AUTO_ALBUM_POLL_SECONDS = 1.0


def setup_logging() -> None:
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt)

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(fmt))
    logging.getLogger().addHandler(file_handler)


setup_logging()
logger = logging.getLogger("face_search_app")

templates = Jinja2Templates(directory=str(APP_DIR / "templates"))

app = FastAPI(title="Face Search App", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


embedder = FaceNetEmbedder()
face_index = FaceFaissIndex(
    embeddings_pkl_path=EMBEDDINGS_PKL,
    faiss_index_path=FAISS_INDEX,
    pca_path=PCA_128,
    dim=128,
    metric="cosine",
)

_results_lock = Lock()
_last_results: Dict[str, Any] = {"timestamp": None, "query": None, "results": []}
_index_lock = RLock()
_watcher_stop = Event()
_watcher_thread: Optional[Thread] = None
_last_album_signature: Optional[tuple[int, int, int]] = None


def _compute_album_signature() -> tuple[int, int, int]:
    """
    Cheap signature for change detection in `static/album`.
    Returns (count, total_size, newest_mtime_ns) for supported image files.
    """
    count = 0
    total_size = 0
    newest_mtime_ns = 0
    if not ALBUM_DIR.exists():
        return (0, 0, 0)

    for p in ALBUM_DIR.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXTS:
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        count += 1
        total_size += int(st.st_size)
        newest_mtime_ns = max(newest_mtime_ns, int(st.st_mtime_ns))
    return (count, total_size, newest_mtime_ns)


def _scan_album_locked(force: bool = False):
    with _index_lock:
        return scan_album(
            static_dir=STATIC_DIR,
            album_dir=ALBUM_DIR,
            embedder=embedder,
            index=face_index,
            force=force,
        )


def _watch_album_loop() -> None:
    global _last_album_signature
    logger.info("Album watcher started (poll interval %.1fs).", AUTO_ALBUM_POLL_SECONDS)
    while not _watcher_stop.is_set():
        try:
            current_sig = _compute_album_signature()
            if _last_album_signature != current_sig:
                summary = _scan_album_locked(force=False)
                _last_album_signature = _compute_album_signature()
                logger.info(
                    "Watcher scan complete: total=%d scanned=%d skipped=%d faces=%d reused=%d elapsed=%.2fs",
                    summary.images_total,
                    summary.images_scanned,
                    summary.images_skipped,
                    summary.faces_indexed,
                    summary.faces_reused,
                    summary.elapsed_seconds,
                )
        except Exception:
            logger.exception("Album watcher scan failed.")
        _watcher_stop.wait(AUTO_ALBUM_POLL_SECONDS)

    logger.info("Album watcher stopped.")


@app.on_event("startup")
def _startup() -> None:
    global _watcher_thread, _last_album_signature
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    ALBUM_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        with _index_lock:
            loaded = face_index.load()
        if loaded and face_index.is_ready():
            logger.info("Loaded embeddings store with %d faces.", len(face_index.records))
        else:
            logger.info("No existing embeddings store found. Run /scan-album.")
    except Exception:
        logger.exception("Failed to load embeddings store. Starting empty.")

    # Initialize baseline signature and start background watcher (checks local album every second).
    _last_album_signature = _compute_album_signature()
    _watcher_stop.clear()
    _watcher_thread = Thread(target=_watch_album_loop, daemon=True, name="album-watcher")
    _watcher_thread.start()


@app.on_event("shutdown")
def _shutdown() -> None:
    _watcher_stop.set()
    if _watcher_thread is not None and _watcher_thread.is_alive():
        _watcher_thread.join(timeout=2.0)


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/wedding-bg")
def wedding_bg() -> FileResponse:
    if not WEDDING_BG_IMAGE.exists():
        raise HTTPException(status_code=404, detail="Wedding background image not found.")
    return FileResponse(str(WEDDING_BG_IMAGE), media_type="image/png")


@app.post("/scan-album")
async def scan_album_endpoint(
    force: bool = Query(False, description="Force rescan even if files are unchanged."),
) -> JSONResponse:
    """
    Scans `static/album/` and builds embeddings + FAISS index.
    """
    global _last_album_signature
    try:
        summary = await run_in_threadpool(
            _scan_album_locked,
            force,
        )
        _last_album_signature = _compute_album_signature()
    except Exception as e:
        logger.exception("Album scan failed.")
        raise HTTPException(status_code=500, detail=f"Scan failed: {e}")

    return JSONResponse(
        {
            "ok": True,
            "summary": {
                "images_total": summary.images_total,
                "images_scanned": summary.images_scanned,
                "images_skipped": summary.images_skipped,
                "faces_indexed": summary.faces_indexed,
                "faces_reused": summary.faces_reused,
                "elapsed_seconds": summary.elapsed_seconds,
            },
        }
    )


@app.post("/upload-face")
async def upload_face_endpoint(
    file: UploadFile = File(...),
    threshold: float = Query(0.59, description="Cosine similarity threshold (0..1)."),
    top_k: int = Query(50, description="Max number of result images to return."),
) -> JSONResponse:
    """
    Upload a face image and search for similar faces in the album index.
    The index is refreshed by the background watcher every second.
    """
    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload.")

    from io import BytesIO
    from PIL import Image

    try:
        with Image.open(BytesIO(raw)) as img:
            img = img.copy()
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    emb512, best_det = await run_in_threadpool(embedder.embed_single_best_face, img)
    if emb512 is None or best_det is None:
        raise HTTPException(status_code=400, detail="No face detected in uploaded image.")

    with _index_lock:
        if not face_index.is_ready() or not face_index.records:
            raise HTTPException(
                status_code=400,
                detail="No faces indexed in album yet. Copy photos to static/album/ and wait a few seconds.",
            )
        try:
            q128 = face_index.project_query_512(emb512)
            grouped = face_index.search_grouped_by_image(
                q128,
                threshold=float(threshold),
                # Limit face-level search for speed on large albums.
                top_k_faces=min(400, max(100, int(top_k) * 4)),
                top_k_images=int(top_k),
            )
        except Exception as e:
            logger.exception("Search failed.")
            raise HTTPException(status_code=500, detail=f"Search failed: {e}")

    # Build response objects and ensure uniqueness by image path on the backend as well.
    results = []
    seen_paths = set()
    for r in grouped:
        rel_path = r.image_rel_path
        if rel_path in seen_paths:
            continue
        seen_paths.add(rel_path)
        results.append(
            {
                "image_rel_path": rel_path,
                "image_url": f"/static/{rel_path}",
                "similarity": float(r.best_similarity),
                "face_box_xyxy": [float(x) for x in r.best_face_box_xyxy],
                "image_width": int(r.image_width),
                "image_height": int(r.image_height),
                "matched_face_probability": float(r.matched_face_probability),
            }
        )

    payload = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "query": {
            "detected_face_box_xyxy": [float(x) for x in best_det.box_xyxy],
            "detected_face_probability": float(best_det.probability),
        },
        "results": results,
    }

    global _last_results
    with _results_lock:
        _last_results = payload

    return JSONResponse({"ok": True, **payload})


@app.get("/results")
def results_endpoint() -> JSONResponse:
    with _results_lock:
        return JSONResponse({"ok": True, **_last_results})


@app.get("/health")
def health() -> JSONResponse:
    with _index_lock:
        return JSONResponse(
            {
                "ok": True,
                "index_ready": face_index.is_ready(),
                "faces_indexed": len(face_index.records),
                "watch_interval_seconds": AUTO_ALBUM_POLL_SECONDS,
            }
        )

