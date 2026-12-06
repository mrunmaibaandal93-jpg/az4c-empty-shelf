"""Part A: find the packs and the gaps in one shelf photo.

Use any method you like: a model you fine-tuned (YOLO, torchvision...) or classical computer vision with numpy and
Pillow. If you trained a model, keep its weights in this repository (for example shelf/weights/best.pt, under 50 MB)
and load them from this file, so detect() works offline on our machine. List any extra packages in requirements.txt.
"""
from __future__ import annotations

from pathlib import Path
from ultralytics import YOLO

WEIGHTS = Path(__file__).parent / "weights" / "best.pt"
_model = None


def _get_model() -> YOLO:
    """Load the trained weights once and reuse them for every photo."""
    global _model
    if _model is None:
        _model = YOLO(str(WEIGHTS))
    return _model

CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]


def detect(image_path: str | Path) -> list[dict]:
    """Every pack and every gap in one shelf photo (a 640x480 JPEG like those in data/shelves/images).

    Return one dict per object:
        {"label": str, "box": [x1, y1, x2, y2], "score": float}
    - label: one of CLASSES. "gap" means one empty facing: the space where one pack should stand.
      Two empty facings side by side are two gaps, each with its own box.
    - box: in pixels, x1 < x2 and y1 < y2, with (0, 0) the top-left corner of the photo.
    - score: your confidence from 0 to 1. Boxes with score >= 0.5 are the ones you "found": only they count for
      the gap counts and the restock list. Lower scores still count for mAP, so you may return them too.
    """
    result = _get_model().predict(str(image_path), imgsz=640, conf=0.01, device="cpu", verbose=False)[0]
    detections = []
    for box, cls, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        detections.append({"label": CLASSES[int(cls)], "box": [round(v, 1) for v in box], "score": float(score)})
    return detections
