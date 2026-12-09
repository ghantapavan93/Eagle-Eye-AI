"""Open embedding models: one for people, one for whole scenes.

* **People** - ``Marqo/marqo-fashionSigLIP`` (Apache-2.0). A SigLIP model tuned on
  clothing: colours, garments, materials. It puts "woman in a black tank top"
  and a crop of her into the same vector space, and also matches photo to photo.
  The Lookout project used FashionCLIP for this; Marqo reports FashionSigLIP
  retrieves clothing better.
* **Scenes** - ``google/siglip2-base-patch16-224`` (Apache-2.0). General
  image-text model for "find the moment": "someone lying on the pavement",
  "a car at night with its door open".
* **Re-identification** - OSNet-x0.25 trained on MSMT17 (torchreid, MIT;
  ONNX export from ``kornia/osnet``). Trained to tell *people* apart rather
  than to describe clothes, so it decides which tracker ids are one person.

Both run locally, fp16 on GPU when present, and return L2-normalised float32
vectors so cosine similarity is a dot product.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

PERSON_MODEL = "hf-hub:Marqo/marqo-fashionSigLIP"
SCENE_MODEL = "google/siglip2-base-patch16-224"
REID_URL = "https://huggingface.co/kornia/osnet/resolve/main/osnet_x0_25_msmt17.onnx"


def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _to_pil(images):
    from PIL import Image

    out = []
    for image in images:
        if isinstance(image, np.ndarray):
            out.append(Image.fromarray(image[:, :, ::-1]))  # BGR -> RGB
        elif isinstance(image, str):
            out.append(Image.open(image).convert("RGB"))
        else:
            out.append(image.convert("RGB"))
    return out


def _normalise(x) -> np.ndarray:
    x = x.float().cpu().numpy()
    return (x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-8)).astype(np.float32)


class PersonEmbedder:
    def __init__(self) -> None:
        import open_clip
        import torch

        self.device = _device()
        model, _, preprocess = open_clip.create_model_and_transforms(PERSON_MODEL)
        self.model = model.to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(PERSON_MODEL)
        self._torch = torch

    @property
    def dim(self) -> int:
        return int(self.embed_text(["x"]).shape[1])

    def embed_images(self, images, batch_size: int = 32) -> np.ndarray:
        torch = self._torch
        pil = _to_pil(images)
        chunks = []
        for i in range(0, len(pil), batch_size):
            batch = torch.stack([self.preprocess(im) for im in pil[i : i + batch_size]]).to(self.device)
            if self.device == "cuda":
                batch = batch.half()
            with torch.no_grad():
                chunks.append(_normalise(self.model.encode_image(batch)))
        return np.concatenate(chunks) if chunks else np.zeros((0, 768), np.float32)

    def embed_text(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        tokens = self.tokenizer(texts).to(self.device)
        with torch.no_grad():
            return _normalise(self.model.encode_text(tokens))


class SceneEmbedder:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.device = _device()
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(SCENE_MODEL, torch_dtype=dtype).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(SCENE_MODEL)
        self._torch = torch
        self._dtype = dtype

    def embed_images(self, images, batch_size: int = 16) -> np.ndarray:
        torch = self._torch
        pil = _to_pil(images)
        chunks = []
        for i in range(0, len(pil), batch_size):
            inputs = self.processor(images=pil[i : i + batch_size], return_tensors="pt").to(self.device)
            inputs["pixel_values"] = inputs["pixel_values"].to(self._dtype)
            with torch.no_grad():
                chunks.append(_normalise(self.model.get_image_features(**inputs)))
        return np.concatenate(chunks) if chunks else np.zeros((0, 768), np.float32)

    def embed_text(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        # SigLIP was trained on max_length padding; other padding hurts retrieval.
        inputs = self.processor(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(self.device)
        with torch.no_grad():
            return _normalise(self.model.get_text_features(**inputs))


class ReIDEmbedder:
    """OSNet re-ID features (512-d) on CPU via onnxruntime; ~2 ms per crop."""

    BATCH = 16  # the ONNX export has a fixed batch dimension
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, path=None):
        import onnxruntime as ort

        from .config import MODELS_DIR

        path = path or MODELS_DIR / "osnet_x0_25_msmt17.onnx"
        if not path.exists():
            import urllib.request

            urllib.request.urlretrieve(REID_URL, path)
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def embed_images(self, images) -> np.ndarray:
        if not len(images):
            return np.zeros((0, 512), dtype=np.float32)
        batch = np.stack([self._prepare(img) for img in _to_pil(images)])
        out = []
        for start in range(0, len(batch), self.BATCH):
            chunk = batch[start:start + self.BATCH]
            padded = np.concatenate([chunk, np.zeros((self.BATCH - len(chunk), *chunk.shape[1:]), np.float32)])
            out.append(self.session.run(None, {self.input: padded})[0][: len(chunk)])
        x = np.concatenate(out)
        return (x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-8)).astype(np.float32)

    def _prepare(self, image) -> np.ndarray:
        x = np.asarray(image.resize((128, 256)), dtype=np.float32) / 255.0
        return ((x - self.MEAN) / self.STD).transpose(2, 0, 1)


@lru_cache(maxsize=1)
def reid_embedder() -> ReIDEmbedder:
    return ReIDEmbedder()


@lru_cache(maxsize=1)
def person_embedder() -> PersonEmbedder:
    return PersonEmbedder()


@lru_cache(maxsize=1)
def scene_embedder() -> SceneEmbedder:
    return SceneEmbedder()
