from pyshacl.constraints.multimodal.clip_scorer import clip_similarity
from pyshacl.constraints.multimodal.image_loader import load_image


def score_image(image_iri: str, expected_description: str) -> float:
    """Load an image IRI and pass its pixels and description to CLIP."""
    with load_image(image_iri) as image:
        return clip_similarity(image, expected_description)
