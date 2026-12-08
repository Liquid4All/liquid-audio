from __future__ import annotations

import json
import math
import re
from collections.abc import Generator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, Self, TypedDict

import torch
from accelerate import init_on_device, load_checkpoint_in_model
from einops import rearrange
from torch import nn
from transformers import Lfm2Config, Lfm2Model

from liquid_audio.data.types import LFM2AudioModelInput
from liquid_audio.model.conformer.encoder import ConformerEncoder, ConformerEncoderConfig
from liquid_audio.model.mlp import MLP
from liquid_audio.model.transformer import MHA, RawLMBackbone, SharedEmbedding, StandardBlock
from liquid_audio.processor import PreprocessorConfig
from liquid_audio.utils import LFMModality, get_model_dir, mel2emb_len, module_exists

if TYPE_CHECKING:
    from transformers.models.lfm2.modeling_lfm2 import Lfm2HybridConvCache


# Interleave schedule ids: ``fixed-<NT>-<NA>@1``, and ``first<F>-<NT>-<NA>@1`` whose first text block is F tokens.
_SCHEDULE = re.compile(r"^(?:fixed|first(?P<first>[1-9]\d*))-(?P<n_text>[1-9]\d*)-(?P<n_audio>[1-9]\d*)@1$")


class LFM2_HFConfig(TypedDict):
    pretrained_model_name_or_path: str
    revision: str


@dataclass(kw_only=True)
class LFM2AudioConfig:
    architectures: list[str]  # for huggingface compatibility

    codebooks: int
    tie_audio_embeddings: bool

    semantic_codebook_factor: float
    codebook_weight: Literal["log", "linear"]
    text_loss_multiplier: float = 1.0
    audio_loss_multiplier: float = 1.0

    # Interleaved generation alternates blocks of text tokens and audio frames: the first text
    # block of a turn holds interleaved_first_n_text tokens (interleaved_n_text when absent), the
    # following ones interleaved_n_text, and each audio block interleaved_n_audio frames.
    interleaved_n_text: int
    interleaved_n_audio: int
    interleaved_first_n_text: int | None = None
    # The `<schedule>+<padding>` id of the policy the model was trained with, absent from
    # checkpoints older than it. Its schedule must agree with the cadence above.
    interleave_policy: str | None = None

    preprocessor: PreprocessorConfig
    encoder: ConformerEncoderConfig
    lfm: Lfm2Config
    depthformer: DepthformerConfig

    def __post_init__(self) -> None:
        if self.interleave_policy is None:
            return
        schedule = self.interleave_policy.partition("+")[0]
        m = _SCHEDULE.match(schedule)
        if m is None:
            raise ValueError(f"unknown interleave schedule {schedule!r} in interleave_policy {self.interleave_policy!r}")
        n_text = int(m["n_text"])
        implied = (n_text, int(m["n_audio"]), int(m["first"] or n_text))
        if implied != (self.interleaved_n_text, self.interleaved_n_audio, self.first_n_text):
            raise ValueError(
                f"interleave_policy {self.interleave_policy!r} sets text/audio/first text blocks of {implied}, "
                f"the config {(self.interleaved_n_text, self.interleaved_n_audio, self.first_n_text)}"
            )

    @property
    def first_n_text(self) -> int:
        """Text tokens in the first block of a turn."""
        return self.interleaved_n_text if self.interleaved_first_n_text is None else self.interleaved_first_n_text

    @classmethod
    def from_dict(cls, config: dict) -> Self:
        """Build the config from a parsed ``config.json``."""
        missing = [k for k in ("interleaved_n_text", "interleaved_n_audio") if k not in config]
        if missing:
            raise ValueError(
                f"config.json lacks {', '.join(missing)}: the text/audio interleave cadence the model was "
                "trained at, which interleaved generation must follow"
            )
        config = dict(config)
        return cls(
            lfm=Lfm2Config(**config.pop("lfm")),
            encoder=ConformerEncoderConfig(**config.pop("encoder")),
            depthformer=DepthformerConfig(**config.pop("depthformer")),
            **config,
        )


@dataclass(kw_only=True)
class DepthformerConfig:
    layers: int
    dim: int
    tie: bool


@dataclass(kw_only=True)
class LFM2AudioModelOutput:
    loss: torch.Tensor
    audio_loss: torch.Tensor
    text_loss: torch.Tensor
    audio_out_tokens: torch.Tensor
    text_tokens: torch.Tensor
    audio_in_tokens: torch.Tensor


# The audio code that ends a reply's audio; an end-of-audio frame carries it in every codebook.
END_OF_AUDIO = 2048


class LFM2AudioModel(nn.Module):
    audio_vocab_size: ClassVar[int] = END_OF_AUDIO + 1

    def __init__(
        self,
        conf: LFM2AudioConfig,
    ):
        super().__init__()

        self.conf = conf
        self.codebooks = conf.codebooks

        ## LFM2 ##
        self.lfm = Lfm2Model(conf.lfm)

        ## Audio encoder ##
        self.conformer = ConformerEncoder(**asdict(conf.encoder))
        self.audio_adapter = MLP(self.conformer._feat_out, self.lfm.config.hidden_size, [self.lfm.config.hidden_size])

        ## Depthformer ##
        self.depthformer_layers = conf.depthformer.layers
        self.depthformer_dim = conf.depthformer.dim
        self.depthformer_tie = conf.depthformer.tie
        self.audio_embedding = SharedEmbedding(
            dim=self.lfm.config.hidden_size,
            vocab_size=self.audio_vocab_size * self.conf.codebooks,
            embed_init_scale=1.0,
            norm_eps=0.00001,
            tie_embedding=conf.tie_audio_embeddings,
        )

        self.codebook_offsets: torch.Tensor
        self.register_buffer("codebook_offsets", torch.arange(self.conf.codebooks) * self.audio_vocab_size)

        self.audio_loss_weights: torch.Tensor
        if conf.codebook_weight == "log":
            weights = (torch.linspace(1, 0, self.codebooks) * math.log(conf.semantic_codebook_factor)).exp()
        else:
            weights = torch.ones((self.codebooks,))
            weights[0] *= conf.semantic_codebook_factor
        self.register_buffer(
            "audio_loss_weights",
            weights,
        )

        scale = 1 / math.sqrt(2 * self.depthformer_layers)

        layers = [
            StandardBlock(MHA(self.depthformer_dim, out_init_scale=scale), out_init_scale=scale)
            for _ in range(self.depthformer_layers)
        ]
        self.depthformer = RawLMBackbone(layers, has_embedding=False)

        self.depth_linear = nn.Linear(self.lfm.config.hidden_size, self.depthformer_dim * self.codebooks)
        self.depth_embeddings = nn.ModuleList(
            [
                SharedEmbedding(
                    dim=self.depthformer_dim,
                    vocab_size=self.audio_vocab_size,
                    tie_embedding=self.depthformer_tie,
                )
                for _ in range(self.codebooks)
            ]
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str | Path,
        *,
        revision: str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
    ) -> Self:
        cache_path = get_model_dir(repo_id, revision=revision)

        with (cache_path / "config.json").open() as f:
            conf = LFM2AudioConfig.from_dict(json.load(f))

        if isinstance(device, str):
            device = torch.device(device)

        with init_on_device(device, include_buffers=True):
            model = cls(conf).to(device=device, dtype=dtype)

        if module_exists("flash_attn"):
            model.lfm.set_attn_implementation("flash_attention_2")
        else:
            model.lfm.set_attn_implementation("sdpa")

        load_checkpoint_in_model(model, cache_path)

        return model

    @torch.no_grad()
    def generate_sequential(
        self,
        *,
        text: torch.Tensor,
        audio_in: torch.Tensor,
        audio_in_lens: torch.Tensor,
        audio_out: torch.Tensor,
        modality_flag: torch.Tensor,
        max_new_tokens: int = 20,
        text_temperature: float | None = None,
        text_top_k: int | None = None,
        audio_temperature: float | None = None,
        audio_top_k: int | None = None,
    ) -> Generator[torch.Tensor, None, None]:
        in_emb = self._prefill(
            text=text,
            audio_in=audio_in,
            audio_in_lens=audio_in_lens,
            audio_out=audio_out,
            modality_flag=modality_flag,
        )

        current_modality: LFMModality = LFMModality.TEXT
        cache: Lfm2HybridConvCache | None = None

        for _ in range(max_new_tokens):
            # breakpoint()
            lfm_out = self.lfm(
                inputs_embeds=in_emb,
                past_key_values=cache,
                use_cache=True,
            )
            output_embeddings = lfm_out.last_hidden_state
            cache = lfm_out.past_key_values

            if current_modality == LFMModality.TEXT:
                text_logits = nn.functional.linear(output_embeddings[0, -1], self.lfm.embed_tokens.weight)
                next_token = self._sample_text_token(text_logits, temperature=text_temperature, top_k=text_top_k)
                yield next_token

                if next_token == 128:  # <|audio_start|>
                    current_modality = LFMModality.AUDIO_OUT
                if next_token == 7:  # <|im_end|>
                    break

                in_emb = self.lfm.embed_tokens(next_token)[None, :]

            elif current_modality == LFMModality.AUDIO_OUT:
                next_token = self._sample_audio_frame(
                    output_embeddings[0, -1],
                    temperature=audio_temperature,
                    top_k=audio_top_k,
                )

                if next_token[0] == END_OF_AUDIO:
                    next_token[:] = END_OF_AUDIO
                    current_modality = LFMModality.TEXT

                yield next_token
                in_emb = self.audio_embedding(next_token + self.codebook_offsets).sum(0)[None, None, :]

    @torch.no_grad()
    def generate_interleaved(
        self,
        *,
        text: torch.Tensor,
        audio_in: torch.Tensor,
        audio_in_lens: torch.Tensor,
        audio_out: torch.Tensor,
        modality_flag: torch.Tensor,
        max_new_tokens: int = 20,
        text_temperature: float | None = None,
        text_top_k: int | None = None,
        audio_temperature: float | None = None,
        audio_top_k: int | None = None,
    ) -> Generator[torch.Tensor, None, None]:
        in_emb = self._prefill(
            text=text,
            audio_in=audio_in,
            audio_in_lens=audio_in_lens,
            audio_out=audio_out,
            modality_flag=modality_flag,
        )

        current_modality: LFMModality = LFMModality.TEXT
        modality_left: int = self.conf.first_n_text
        cache: Lfm2HybridConvCache | None = None

        text_done: bool = False

        for _ in range(max_new_tokens):
            modality_left -= 1
            lfm_out = self.lfm(
                inputs_embeds=in_emb,
                past_key_values=cache,
                use_cache=True,
            )
            output_embeddings = lfm_out.last_hidden_state
            cache = lfm_out.past_key_values

            if current_modality == LFMModality.TEXT:
                text_logits = nn.functional.linear(output_embeddings[0, -1], self.lfm.embed_tokens.weight)
                next_token = self._sample_text_token(text_logits, temperature=text_temperature, top_k=text_top_k)

                if next_token == 7:  # <|im_end|>
                    break

                yield next_token

                if next_token == 130:  # <|text_end|>
                    text_done = True
                if not modality_left or text_done:
                    current_modality = LFMModality.AUDIO_OUT
                    modality_left = self.conf.interleaved_n_audio

                in_emb = self.lfm.embed_tokens(next_token)[None, :]

            elif current_modality == LFMModality.AUDIO_OUT:
                next_token = self._sample_audio_frame(
                    output_embeddings[0, -1],
                    temperature=audio_temperature,
                    top_k=audio_top_k,
                )

                if not modality_left and not text_done:
                    current_modality = LFMModality.TEXT
                    modality_left = self.conf.interleaved_n_text

                if next_token[0] == END_OF_AUDIO:
                    next_token[:] = END_OF_AUDIO
                    current_modality = LFMModality.TEXT

                yield next_token
                in_emb = self.audio_embedding(next_token + self.codebook_offsets).sum(0)[None, None, :]

    def _prefill(
        self,
        *,
        text: torch.Tensor,
        audio_in: torch.Tensor,
        audio_in_lens: torch.Tensor,
        audio_out: torch.Tensor,
        modality_flag: torch.Tensor,
    ) -> torch.Tensor:
        ## Sanity check
        assert len(text.shape) == 2
        assert len(audio_in.shape) == 2
        assert len(audio_in_lens.shape) == 1
        assert len(audio_out.shape) == 2
        assert len(modality_flag.shape) == 2

        assert text.shape[0] == 1

        assert audio_in.shape[0] == 128
        assert audio_out.shape[0] >= self.codebooks

        assert (modality_flag == LFMModality.TEXT).sum() == text.shape[1]
        assert (modality_flag == LFMModality.AUDIO_OUT).sum() == audio_out.shape[1]
        assert (modality_flag == LFMModality.AUDIO_IN).sum() == mel2emb_len(audio_in_lens).sum()
        assert audio_in.shape[1] == audio_in_lens.sum()

        # Text embeddings
        text_emb = self.lfm.embed_tokens(text[0])
        text_mask = modality_flag == LFMModality.TEXT

        # Audio-in embeddings
        ## Batch and pad
        audio_in_list = audio_in.mT.split(audio_in_lens.tolist())
        if audio_in_list:
            padded_audio_in = nn.utils.rnn.pad_sequence(audio_in_list, batch_first=True)
        else:
            padded_audio_in = text_emb.new_empty((0, 8 + 1, 128))

        ## Encode
        audio_enc, audio_in_len = self.conformer(padded_audio_in.mT.to(text_emb.dtype), audio_in_lens)

        ## Unbatch, unpad
        len_mask = torch.arange(audio_enc.shape[-1], device=audio_enc.device).unsqueeze(0) < audio_in_len.unsqueeze(1)
        audio_enc_concatenated = audio_enc.mT[len_mask]

        ## Adapt
        audio_in_emb = self.audio_adapter(audio_enc_concatenated)
        audio_in_mask = modality_flag == LFMModality.AUDIO_IN
        assert audio_in_emb.shape[0] == audio_in_mask.sum()

        # Audio-out embeddings
        offset_audio_tokens = audio_out[: self.codebooks] + self.codebook_offsets.unsqueeze(1)
        audio_out_emb = self.audio_embedding(offset_audio_tokens).sum(0, dtype=text_emb.dtype)
        audio_out_mask = modality_flag == LFMModality.AUDIO_OUT
        assert audio_out_emb.shape[0] == audio_out_mask.sum()

        # Assemble LFM input
        B, L, D = *modality_flag.shape, self.lfm.config.hidden_size

        in_emb = text_emb.new_empty((B, L, D))

        in_emb[text_mask] = text_emb
        in_emb[audio_in_mask] = audio_in_emb
        in_emb[audio_out_mask] = audio_out_emb

        return in_emb

    def logits(
        self,
        batch: LFM2AudioModelInput,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute logits + labels for a training step."""
        in_emb = self._prefill(
            text=batch.text,
            audio_in=batch.audio_in,
            audio_in_lens=batch.audio_in_lens,
            audio_out=batch.audio_out,
            modality_flag=batch.modality_flag,
        )

        # Run LFM input
        out_emb = self.lfm(inputs_embeds=in_emb, use_cache=False).last_hidden_state

        # Prepare logits and labels
        out_emb_shifted = out_emb[:, :-1]

        text_mask = batch.modality_flag == LFMModality.TEXT
        audio_out_mask = batch.modality_flag == LFMModality.AUDIO_OUT

        # Text
        ## embeddings
        supervised_text_mask = torch.logical_and(text_mask, batch.supervision_mask)[:, 1:]
        text_out_emb = out_emb_shifted[supervised_text_mask]
        text_logits = nn.functional.linear(text_out_emb, self.lfm.embed_tokens.weight)

        ## labels
        shifted_text_mask = torch.logical_and(text_mask, batch.supervision_mask).clone()
        shifted_text_mask[:, 0] = False
        shifted_text_tokens = batch.text[0, shifted_text_mask[text_mask]]

        # Audio out
        ## embeddings
        supervised_audio_mask = torch.logical_and(audio_out_mask, batch.supervision_mask)[:, 1:]
        audio_output_embeddings = out_emb_shifted[supervised_audio_mask]

        ## labels
        shifted_audio_mask = torch.logical_and(audio_out_mask, batch.supervision_mask).clone()
        shifted_audio_mask[:, 0] = False  # drop first timestep
        shifted_audio_tokens = batch.audio_out[: self.codebooks, shifted_audio_mask[audio_out_mask]]

        depthformer_in = rearrange(
            self.depth_linear(audio_output_embeddings),
            "L (C D) -> L C D",
            C=self.codebooks,
            D=self.depthformer_dim,
        )

        depthformer_tokens = torch.stack(
            [emb_layer(cur_tokens) for cur_tokens, emb_layer in zip(shifted_audio_tokens, self.depth_embeddings, strict=True)],
            1,
        )
        depthformer_tokens[:, -1] *= 0
        depthformer_tokens = depthformer_tokens.roll(1, 1)
        depthformer_in += depthformer_tokens

        if depthformer_in.numel() == 0:
            depthformer_in = rearrange(depthformer_in, "L C D -> C L D")

        # Split
        # Depthformer cannot handle batch size > 16k (= 2**14)
        should_split = len(depthformer_in) >= 2**14
        k = int(math.log2(len(depthformer_in))) - 14 + 1 if should_split else 0
        num_chunks = 2**k
        depthformer_out = torch.cat([self.depthformer(chunk_in) for chunk_in in depthformer_in.chunk(num_chunks)])

        if depthformer_out.numel() == 0:
            depthformer_out = rearrange(depthformer_out, "C L D -> L C D")

        depthformer_logits = torch.stack(
            [self.depth_embeddings[i].get_logits(depthformer_out[:, i]) for i in range(self.codebooks)]  # type: ignore[operator]
        )
        audio_logits = rearrange(depthformer_logits, "C L V -> (L C) V")
        shifted_audio_tokens = rearrange(shifted_audio_tokens, "C L -> (L C)")

        return text_logits, audio_logits, shifted_text_tokens, shifted_audio_tokens

    def forward(
        self,
        batch: LFM2AudioModelInput,
    ) -> LFM2AudioModelOutput:
        """Compute cross-entropy loss for the batch."""
        text_logits, audio_logits, text_labels, audio_labels = self.logits(batch)

        text_loss = nn.functional.cross_entropy(text_logits, text_labels, ignore_index=-100, reduction="none")

        audio_loss = nn.functional.cross_entropy(audio_logits, audio_labels, ignore_index=-100, reduction="none")
        audio_loss = rearrange(audio_loss, "(L C) -> L C", C=self.codebooks)
        audio_loss = (audio_loss * self.audio_loss_weights).sum(-1) / self.audio_loss_weights.sum()

        text_tokens = text_loss.numel()
        audio_tokens = audio_loss.numel()
        weighted_tokens = self.conf.text_loss_multiplier * text_tokens + self.conf.audio_loss_multiplier * audio_tokens

        loss = (self.conf.text_loss_multiplier * text_loss.sum() + self.conf.audio_loss_multiplier * audio_loss.sum()) / (
            weighted_tokens + 1e-6
        )

        return LFM2AudioModelOutput(
            loss=loss,
            audio_loss=audio_loss.sum() / (audio_tokens + 1e-6),
            text_loss=text_loss.sum() / (text_tokens + 1e-6),
            audio_out_tokens=torch.tensor(batch.audio_out.shape[1], device=loss.device),
            text_tokens=(batch.text[0] > 0).sum(),
            audio_in_tokens=mel2emb_len(batch.audio_in_lens).sum(),
        )

    def _sample_text_token(
        self, logits: torch.Tensor, *, temperature: float | None = None, top_k: int | None = None
    ) -> torch.Tensor:
        greedy = temperature is None or temperature <= 0 or top_k == 1
        if greedy:
            next_token = logits.argmax(keepdim=True)
        else:
            assert isinstance(temperature, float) and temperature > 0
            logits /= temperature
            if top_k is not None:
                min_score = torch.topk(logits, top_k).values[-1]
                to_remove = logits < min_score
                logits = torch.masked_fill(logits, to_remove, -float("inf"))
            probs = logits.softmax(0)
            next_token = torch.multinomial(probs, 1)

        return next_token

    def _sample_audio_frame(
        self,
        embedding: torch.Tensor,  # lfm_dim sized vecto
        *,
        temperature: float | None = None,
        top_k: int | None = None,
    ) -> torch.Tensor:
        greedy = temperature is None or temperature <= 0 or top_k == 1

        def draw(logits: torch.Tensor) -> torch.Tensor:
            if greedy:
                return logits.argmax(keepdim=True)
            assert isinstance(temperature, float) and temperature > 0
            logits = logits / temperature
            if top_k is not None:
                min_score = torch.topk(logits, top_k).values[-1]
                logits = torch.masked_fill(logits, logits < min_score, -float("inf"))
            return torch.multinomial(logits.softmax(0), 1)

        depthformer_in = rearrange(self.depth_linear(embedding), "(C D) -> C D", C=self.codebooks, D=self.depthformer_dim)
        depthformer_token = torch.zeros_like(depthformer_in[0])
        cache = None

        out_tokens: list[torch.Tensor] = []
        for i in range(self.codebooks):
            cur_depthformer_input = depthformer_in[i] + depthformer_token
            depthformer_out, cache = self.depthformer.forward_cached(cur_depthformer_input[None, None, :], cache)
            depthformer_logits = self.depth_embeddings[i].get_logits(depthformer_out.squeeze())  # type: ignore[operator]

            next_token = draw(depthformer_logits)
            if i > 0 and bool((next_token == END_OF_AUDIO) & (out_tokens[0] != END_OF_AUDIO)):
                # A trained frame ends the audio in every codebook or in none, and codebook 0 has
                # not: draw this code again without end-of-audio, which samples the masked
                # distribution and leaves every other draw as it was.
                depthformer_logits[END_OF_AUDIO] = -float("inf")
                next_token = draw(depthformer_logits)

            out_tokens.append(next_token)
            depthformer_token = self.depth_embeddings[i](next_token).squeeze()

        return torch.cat(out_tokens)
