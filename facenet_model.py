from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceDetection:
    """A single detected face plus the aligned crop tensor used for embedding."""

    box_xyxy: Tuple[float, float, float, float]  # in ORIGINAL image coordinates
    probability: float
    face_tensor: torch.Tensor  # shape: (3, 160, 160), float tensor suitable for FaceNet


class FaceNetEmbedder:
    """
    Face detection (MTCNN) + embedding (FaceNet InceptionResnetV1).

    Notes:
    - The underlying model returns 512D embeddings; downstream code can project to 128D if needed.
    - Uses an internal resize for faster detection on very large images, while returning boxes in
      original image coordinates.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        mtcnn_min_face_size: int = 20,
        detect_max_side: int = 1600,
    ) -> None:
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.detect_max_side = int(detect_max_side)

        # keep_all=True because album images may contain multiple faces.
        self.mtcnn = MTCNN(
            image_size=160,
            margin=0,
            min_face_size=int(mtcnn_min_face_size),
            thresholds=(0.6, 0.7, 0.7),
            factor=0.709,
            post_process=True,
            keep_all=True,
            device=self.device,
        )

        # Pretrained on VGGFace2.
        self.resnet = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

    @staticmethod
    def _to_pil_rgb(image: Image.Image) -> Image.Image:
        # EXIF transpose avoids wrong orientation (very common for phone photos).
        image = ImageOps.exif_transpose(image)
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image

    def _resize_for_detection(self, image: Image.Image) -> Tuple[Image.Image, float, float]:
        w, h = image.size
        max_side = max(w, h)
        if max_side <= self.detect_max_side:
            return image, 1.0, 1.0

        scale = self.detect_max_side / float(max_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = image.resize((new_w, new_h), Image.BILINEAR)
        return resized, new_w / float(w), new_h / float(h)

    def detect_faces(self, image: Image.Image) -> List[FaceDetection]:
        """
        Detects all faces in the image and returns aligned crops and boxes.
        Boxes are returned in ORIGINAL image coordinates.
        """
        img = self._to_pil_rgb(image)
        original_w, original_h = img.size

        det_img, sx, sy = self._resize_for_detection(img)
        boxes, probs = self.mtcnn.detect(det_img)

        if boxes is None or len(boxes) == 0 or probs is None:
            return []

        # Extract aligned face tensors (in resized image coordinates).
        try:
            face_tensors = self.mtcnn.extract(det_img, boxes, save_path=None)
        except Exception:
            logger.exception("Failed to extract faces with MTCNN.")
            return []

        detections: List[FaceDetection] = []
        for i in range(len(boxes)):
            prob = float(probs[i]) if probs[i] is not None else 0.0
            if face_tensors is None:
                continue
            face = face_tensors[i]
            if face is None:
                continue

            x1, y1, x2, y2 = [float(v) for v in boxes[i].tolist()]
            # Map boxes back to original coordinates.
            if sx > 0 and sy > 0:
                x1, x2 = x1 / sx, x2 / sx
                y1, y2 = y1 / sy, y2 / sy

            # Clamp to original image bounds.
            x1 = max(0.0, min(x1, float(original_w - 1)))
            y1 = max(0.0, min(y1, float(original_h - 1)))
            x2 = max(0.0, min(x2, float(original_w - 1)))
            y2 = max(0.0, min(y2, float(original_h - 1)))

            detections.append(
                FaceDetection(
                    box_xyxy=(x1, y1, x2, y2),
                    probability=prob,
                    face_tensor=face,
                )
            )

        return detections

    @torch.inference_mode()
    def embed_faces(self, face_tensors: Iterable[torch.Tensor]) -> np.ndarray:
        """
        Computes 512D FaceNet embeddings for a batch of face tensors.
        Returns a float32 numpy array of shape (N, 512).
        """
        faces = list(face_tensors)
        if not faces:
            return np.zeros((0, 512), dtype=np.float32)

        batch = torch.stack(faces, dim=0).to(self.device)  # (N, 3, 160, 160)
        embeddings = self.resnet(batch)  # (N, 512)
        emb = embeddings.detach().cpu().numpy().astype(np.float32, copy=False)
        return emb

    def embed_single_best_face(self, image: Image.Image) -> Tuple[Optional[np.ndarray], Optional[FaceDetection]]:
        """
        Detects faces and returns the embedding for the 'best' face (highest probability,
        tie-broken by largest area).
        """
        dets = self.detect_faces(image)
        if not dets:
            return None, None

        def score(d: FaceDetection) -> Tuple[float, float]:
            x1, y1, x2, y2 = d.box_xyxy
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            return (d.probability, area)

        best = max(dets, key=score)
        emb512 = self.embed_faces([best.face_tensor])
        return (emb512[0] if emb512.shape[0] == 1 else None), best

