from functools import lru_cache
from math import isfinite
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL.Image import Image
    from transformers import CLIPModel, CLIPProcessor


MODEL_ID = "openai/clip-vit-base-patch32"
MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
_model_lock = Lock()


@lru_cache(maxsize=1)
def _load_clip() -> tuple["CLIPModel", "CLIPProcessor"]:
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = CLIPModel.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, use_safetensors=False, weights_only=True
    ).eval()
    return model, processor


def clip_similarity(image: "Image", text: str) -> float:
    """Return one image–text cosine similarity from CLIP."""
    try:
        import torch

        with _model_lock:
            model, processor = _load_clip()
    except ImportError as error:
        raise ImportError("CLIP scoring requires the pySHACL clip extra.") from error

    inputs = processor(images=image, text=text, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        outputs = model(**inputs, return_dict=True)
        # CLIP's forward pass returns unit embeddings and separately scales its logits.
        score = (outputs.image_embeds * outputs.text_embeds).sum().item()

    if not isfinite(score):
        raise ValueError("CLIP returned a non-finite cosine similarity.")
    # Allow for floating-point rounding at the cosine bounds.
    return float(min(1.0, max(-1.0, score)))
