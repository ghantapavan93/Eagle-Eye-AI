"""Download every model once, at image build time, so the first visitor waits for nothing.

    python -m eagleeye.warmup
"""

from __future__ import annotations

import numpy as np

from .config import Settings
from .detection import Detector
from .embeddings import person_embedder, reid_embedder, scene_embedder
from .search import text_similarity


def main() -> None:
    settings = Settings()
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    for weights in (settings.yolo_weights, settings.yolo_weights.replace("yolov8s.pt", "yolov8n.pt")):
        # Loads pose, object and YOLO-World weights (and YOLO-World's CLIP text model).
        Detector(weights, 0.3, pose_weights=settings.pose_weights, world_weights=settings.world_weights)(blank)
    person_embedder().embed_text(["a person in a red jacket"])
    scene_embedder().embed_text(["a person lying on the ground"])
    reid_embedder().embed_images([blank[:256, :128]])
    text_similarity("a red jacket", ["red coat"])
    print("all models cached")


if __name__ == "__main__":
    main()
