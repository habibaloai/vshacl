from types import SimpleNamespace

import pytest

from pyshacl.constraints.multimodal import clip_scorer


@pytest.mark.parametrize(("text_embedding", "expected"), [([0.6, 0.8], 0.6), ([-1.0, 0.0], -1.0)])
def test_clip_similarity_uses_unit_embeddings(monkeypatch, text_embedding, expected):
    torch = pytest.importorskip("torch")
    image = object()

    def processor(**kwargs):
        assert kwargs == {"images": image, "text": "a bridge", "truncation": True, "return_tensors": "pt"}
        return {"pixel_values": "pixels", "input_ids": "tokens"}

    def model(**kwargs):
        assert torch.is_inference_mode_enabled()
        assert kwargs == {"pixel_values": "pixels", "input_ids": "tokens", "return_dict": True}
        return SimpleNamespace(
            image_embeds=torch.tensor([[1.0, 0.0]]),
            text_embeds=torch.tensor([text_embedding]),
            logits_per_image=torch.tensor([[50.0]]),
        )

    monkeypatch.setattr(clip_scorer, "_load_clip", lambda: (model, processor))

    score = clip_scorer.clip_similarity(image, "a bridge")

    assert type(score) is float
    assert score == pytest.approx(expected)


def test_clip_similarity_rejects_nonfinite_output(monkeypatch):
    torch = pytest.importorskip("torch")
    outputs = SimpleNamespace(
        image_embeds=torch.tensor([[1.0, 0.0]]),
        text_embeds=torch.tensor([[float("nan"), 0.0]]),
    )
    monkeypatch.setattr(clip_scorer, "_load_clip", lambda: (lambda **kwargs: outputs, lambda **kwargs: {}))

    with pytest.raises(ValueError, match="non-finite cosine similarity"):
        clip_scorer.clip_similarity(object(), "a bridge")
