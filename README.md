# Face Search App (MTCNN + FaceNet + FAISS)

AI-powered photo search that finds matching faces inside an image album.

## Features

- Face detection: **MTCNN**
- Face embeddings: **FaceNet (InceptionResnetV1 pretrained on VGGFace2)**
- Fast vector search: **FAISS**
- Handles **multiple faces per photo**
- Shows **similarity score** and returns **face bounding boxes** (frontend highlights them)
- Persists index + embeddings to disk for fast subsequent startup

## Folder structure

```
face-search-app/
  main.py
  facenet_model.py
  search_engine.py
  scan_album.py
  requirements.txt
  templates/
    index.html
  static/
    album/         # put your photos here
    embeddings/    # generated: embeddings.pkl, faiss.index, pca_128.npz, logs
```

## Setup

From `face-search-app/`:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Put your photos into:

- `static/album/`

Supported formats: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`

## Run

```bash
uvicorn main:app --reload
```

Open:

- `http://127.0.0.1:8000/`

## Usage

1. Click **Scan Album** (builds embeddings + FAISS index under `static/embeddings/`)
2. Upload a face photo and click **Search**
3. View matches in the gallery (similarity + face highlight box)

## Notes on embedding size (128D)

The underlying FaceNet model produces **512D** embeddings. This app computes a **dataset PCA projection** (saved to `static/embeddings/pca_128.npz`) and stores/searches **128D normalized vectors** in FAISS, matching the project requirement while keeping cosine similarity meaningful.

