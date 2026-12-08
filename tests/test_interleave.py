import itertools
import json
from pathlib import Path

import pytest
import torch
from conftest import CODEBOOKS, scripted, text_prompt, tiny_config

from liquid_audio.model.lfm2_audio import LFM2AudioConfig, LFM2AudioModel

TEXT_END, IM_END, END_OF_AUDIO = 130, 7, 2048


def schedule(model: LFM2AudioModel, *, text_tokens: int, audio_frames: int) -> list[tuple[str, int]]:
    """Runs of (modality, length) that interleaved generation yields for a reply of the given size.

    The samplers are scripted: the reply's text then <|text_end|>, its audio frames then one
    end-of-audio frame, and <|im_end|> once both are spent.
    """
    model._sample_text_token = scripted(  # type: ignore[method-assign]
        [torch.tensor([10])] * text_tokens + [torch.tensor([TEXT_END])], then=torch.tensor([IM_END])
    )
    model._sample_audio_frame = scripted(  # type: ignore[method-assign]
        [torch.ones(CODEBOOKS, dtype=torch.long)] * audio_frames, then=torch.full((CODEBOOKS,), END_OF_AUDIO)
    )
    out = model.generate_interleaved(**text_prompt([1, 6, 10, 11]), max_new_tokens=1000)
    return [(kind, len(list(run))) for kind, run in itertools.groupby("text" if t.numel() == 1 else "audio" for t in out)]


def test_existing_configs_keep_their_schedule(tiny_model):
    # The schedule of liquid-audio 1.3.0: blocks of 6 text tokens and 12 audio frames, the
    # <|text_end|> ending the text, and the rest of the audio through its end-of-audio frame.
    assert schedule(tiny_model(), text_tokens=15, audio_frames=30) == [
        ("text", 6),
        ("audio", 12),
        ("text", 6),
        ("audio", 12),
        ("text", 3 + 1),
        ("audio", 6 + 1),
    ]


def test_the_first_text_block_has_its_own_length(tiny_model):
    model = tiny_model(interleaved_first_n_text=12, interleave_policy="first12-6-9@1+none", interleaved_n_audio=9)
    assert schedule(model, text_tokens=25, audio_frames=30) == [
        ("text", 12),
        ("audio", 9),
        ("text", 6),
        ("audio", 9),
        ("text", 6),
        ("audio", 9),
        ("text", 1 + 1),
        ("audio", 3 + 1),
    ]


def test_a_config_without_its_cadence_is_refused(tmp_path: Path):
    config = tiny_config()
    del config["interleaved_n_audio"]
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="lacks interleaved_n_audio"):
        LFM2AudioModel.from_pretrained(tmp_path, device="cpu")


def _accepts(policy: str, first_n_text: int | None) -> bool:
    try:
        LFM2AudioConfig.from_dict(tiny_config(interleave_policy=policy, interleaved_first_n_text=first_n_text))
    except ValueError:
        return False
    return True


def test_the_policy_must_match_the_cadence():
    # The config's cadence is 6 text tokens and 12 audio frames.
    wrong = [
        ("fixed-6-9@1+none", None),
        ("first12-6-12@1+none", None),
        ("fixed-6-12@1+none", 12),
        ("fixed-6-12@2+none", None),
        ("chunked-6-12@1+none", None),
    ]
    right = [("fixed-6-12@1+none", None), ("fixed-6-12@1+none", 6), ("first12-6-12@1+vispad@1;m=2", 12)]
    assert [row for row in wrong if _accepts(*row)] == []
    assert [row for row in right if not _accepts(*row)] == []
