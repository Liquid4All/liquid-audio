import torch
from conftest import text_prompt

from liquid_audio.model.lfm2_audio import END_OF_AUDIO, LFM2AudioModel


def favour_end_of_audio(model: LFM2AudioModel, codebook: int) -> None:
    """Make end-of-audio the most likely code of one codebook, whatever the frame."""
    emb = model.depth_embeddings[codebook]
    logits = emb.get_logits

    def biased(x: torch.Tensor) -> torch.Tensor:
        out = logits(x)  # type: ignore[operator]
        out[END_OF_AUDIO] = out.max() + 5
        return out

    emb.get_logits = biased  # type: ignore[assignment]


def partial_frames(frames: list[torch.Tensor]) -> list[list[int]]:
    """Frames that carry end-of-audio in some codebooks but not all, which no decoder accepts."""
    return [f.tolist() for f in frames if bool((f == END_OF_AUDIO).any()) and not bool((f == END_OF_AUDIO).all())]


def test_end_of_audio_in_a_later_codebook_never_reaches_a_frame(tiny_model):
    model = tiny_model()
    favour_end_of_audio(model, codebook=3)
    embedding = torch.randn(model.lfm.config.hidden_size)

    frames = [model._sample_audio_frame(embedding)]
    for seed in range(20):
        torch.manual_seed(seed)
        frames.append(model._sample_audio_frame(embedding, temperature=1.0, top_k=4))
    torch.manual_seed(0)
    frames += [t for t in model.generate_interleaved(**text_prompt([1, 6, 10, 11]), max_new_tokens=60) if t.numel() > 1]

    assert len(frames) > 21
    assert partial_frames(frames) == []
