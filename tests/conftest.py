from collections.abc import Callable, Iterator
from typing import Any

import pytest
import torch

from liquid_audio.model.lfm2_audio import LFM2AudioConfig, LFM2AudioModel
from liquid_audio.utils import LFMModality

CODEBOOKS = 8


def tiny_config(**overrides: Any) -> dict[str, Any]:
    """A ``config.json`` in the LFM2.5-Audio layout, scaled down to run on a CPU in milliseconds."""
    config: dict[str, Any] = {
        "architectures": ["Lfm2AudioForConditionalGeneration"],
        "codebooks": CODEBOOKS,
        "tie_audio_embeddings": False,
        "semantic_codebook_factor": 100,
        "codebook_weight": "log",
        "interleaved_n_text": 6,
        "interleaved_n_audio": 12,
        "preprocessor": {},
        "encoder": {
            "feat_in": 128,
            "feat_out": -1,
            "n_layers": 1,
            "d_model": 16,
            "subsampling": "dw_striding",
            "subsampling_factor": 8,
            "subsampling_conv_channels": 8,
            "causal_downsampling": False,
            "reduction": None,
            "reduction_position": None,
            "reduction_factor": 1,
            "ff_expansion_factor": 4,
            "self_attention_model": "rel_pos",
            "n_heads": 2,
            "att_context_size": [-1, -1],
            "xscaling": False,
            "untie_biases": True,
            "pos_emb_max_len": 5000,
            "conv_kernel_size": 9,
            "conv_norm_type": "batch_norm",
            "conv_context_size": None,
            "dropout": 0.1,
            "dropout_pre_encoder": 0.1,
            "dropout_emb": 0,
            "dropout_att": 0.1,
        },
        "lfm": {
            "vocab_size": 256,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "layer_types": ["conv", "full_attention"],
            "max_position_embeddings": 4096,
        },
        "depthformer": {"layers": 1, "dim": 64, "tie": True},
    }
    config.update(overrides)
    return config


@pytest.fixture
def tiny_model() -> Callable[..., LFM2AudioModel]:
    """Build a randomly initialised model from ``tiny_config(**overrides)``, the same weights each time."""

    def build(**overrides: Any) -> LFM2AudioModel:
        torch.manual_seed(0)
        return LFM2AudioModel(LFM2AudioConfig.from_dict(tiny_config(**overrides))).eval()

    return build


def text_prompt(tokens: list[int]) -> dict[str, Any]:
    """Model inputs for a text-only prompt."""
    return {
        "text": torch.tensor([tokens]),
        "audio_in": torch.zeros(128, 0),
        "audio_in_lens": torch.zeros(0, dtype=torch.long),
        "audio_out": torch.zeros(CODEBOOKS, 0, dtype=torch.long),
        "modality_flag": torch.full((1, len(tokens)), int(LFMModality.TEXT)),
    }


def scripted(values: list[torch.Tensor], then: torch.Tensor) -> Callable[..., torch.Tensor]:
    """A sampler that returns ``values`` in order, then ``then`` forever."""
    it: Iterator[torch.Tensor] = iter(values)

    def sample(*_: Any, **__: Any) -> torch.Tensor:
        return next(it, then).clone()

    return sample
