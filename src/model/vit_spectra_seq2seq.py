import torch
from torch import nn
from typing import Optional, Dict, List, Any
from transformers import PreTrainedModel, PretrainedConfig, GenerationMixin
from transformers.models.vit.modeling_vit import (
    ViTPreTrainedModel,
    ViTEncoder,
    ViTPooler,
    ViTConfig,
)
from transformers.modeling_outputs import BaseModelOutput
from transformers.utils import ModelOutput
from dataclasses import dataclass

@dataclass
class LogitsOutput(ModelOutput):
    """Minimal output structure with a ``logits`` attribute used during generation."""

    logits: torch.Tensor


class PatchDropout(nn.Module):
    """Implementation of PatchDropout from https://arxiv.org/abs/2212.00794."""

    def __init__(self, prob: float = 0.5, exclude_first_token: bool = True) -> None:
        super().__init__()
        assert 0 <= prob < 1.0
        self.prob = prob
        self.exclude_first_token = exclude_first_token

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore
        if not self.training or self.prob == 0.0:
            return x

        if self.exclude_first_token:
            cls_tokens, x = x[:, :1], x[:, 1:]
        else:
            cls_tokens = torch.jit.annotate(torch.Tensor, x[:, :1])

        batch = x.size(0)
        num_tokens = x.size(1)

        batch_indices = torch.arange(batch)
        batch_indices = batch_indices[..., None]

        keep_prob = 1 - self.prob
        num_patches_keep = max(1, int(num_tokens * keep_prob))

        rand = torch.randn(batch, num_tokens)
        patch_indices_keep = rand.topk(num_patches_keep, dim=-1).indices

        x = x[batch_indices, patch_indices_keep]

        if self.exclude_first_token:
            x = torch.cat((cls_tokens, x), dim=1)

        return x


class SpectraViTConfig(ViTConfig):
    """Extension of ViTConfig with a spectra length parameter."""

    model_type = "spectra_vit"

    def __init__(self, image_dim: int = 1, **kwargs) -> None:
        super().__init__(**kwargs)
        self.image_dim = image_dim


class SpectraPatchEmbeddings(nn.Module):
    """Patch embedding module supporting 1D spectra and 2D images."""

    def __init__(self, config: SpectraViTConfig) -> None:
        super().__init__()
        self.is_1d = getattr(config, "image_dim", 1) == 1
        hidden_size = config.hidden_size
        patch_size = config.patch_size
        if self.is_1d:
            self.patch_size = patch_size if isinstance(patch_size, int) else patch_size[0]
            self.num_channels = 1
            self.num_patches = config.image_size // self.patch_size
            self.projection = nn.Conv1d(1, hidden_size, kernel_size=self.patch_size, stride=self.patch_size)
        else:
            patch_size = patch_size if isinstance(patch_size, (tuple, list)) else (patch_size, patch_size)
            image_size = (config.image_size, config.image_size)
            self.num_channels = config.num_channels
            self.num_patches = (image_size[1] // patch_size[1]) * (image_size[0] // patch_size[0])
            self.projection = nn.Conv2d(self.num_channels, hidden_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_1d:
            if x.dim() == 2:
                x = x.unsqueeze(1)
            embeddings = self.projection(x).transpose(1, 2)
        else:
            embeddings = self.projection(x).flatten(2).transpose(1, 2)
        return embeddings


class SpectraEmbeddings(nn.Module):
    """Embeddings with positional encodings for spectra."""

    def __init__(self, config: SpectraViTConfig) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        self.patch_embeddings = SpectraPatchEmbeddings(config)
        num_patches = self.patch_embeddings.num_patches
        self.position_embeddings = nn.Parameter(torch.randn(1, num_patches + 1, config.hidden_size))
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.config = config

    def forward(
        self,
        spectra: torch.Tensor,
    ) -> torch.Tensor:
        if self.patch_embeddings.is_1d:
            batch_size, length = spectra.shape[0], spectra.shape[-1]
            embeddings = self.patch_embeddings(spectra)  # Only apply projection (Conv1d)
        else:
            if spectra.dim() == 3:
                spectra = spectra.unsqueeze(1)
            batch_size, _, height, width = spectra.shape
            embeddings = self.patch_embeddings(spectra)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        embeddings = torch.cat((cls_tokens, embeddings), dim=1)
        embeddings = embeddings + self.position_embeddings
        embeddings = self.dropout(embeddings)  # this dropout means randomly set embedding digits to 0. This is not patch dropout
        return embeddings


class EarlyFusionSpectraEmbeddings(nn.Module):
    """Patch embeddings for multiple modalities, concatenated before the encoder."""

    def __init__(self, config: "SpectraViTSeq2SeqConfig") -> None:
        super().__init__()
        if not config.modalities:
            raise ValueError("modalities must be provided for EarlyFusionSpectraEmbeddings")
        self.modalities = list(config.modalities)
        patch_embeddings = {}
        modality_num_patches: Dict[str, int] = {}
        for m in self.modalities:
            enc_cfg = config.encoders.get(m, {})
            vit_cfg = SpectraViTConfig(
                hidden_size=config.d_model,
                patch_size=enc_cfg.get("patch_size", config.patch_size),
                image_size=enc_cfg.get("image_size", config.image_size),
                num_channels=1,
                image_dim=enc_cfg.get("image_dim", config.image_dim),
            )
            patch_embeddings[m] = SpectraPatchEmbeddings(vit_cfg)
            modality_num_patches[m] = patch_embeddings[m].num_patches
        self.patch_embeddings = nn.ModuleDict(patch_embeddings)
        self.modality_num_patches = modality_num_patches
        total_patches = sum(modality_num_patches.values())
        if total_patches <= 0:
            raise ValueError("Total number of patches must be > 0 for early fusion")
        self.total_patches = total_patches
        self.cls_token = nn.Parameter(torch.randn(1, 1, config.d_model))
        self.position_embeddings = nn.Parameter(torch.randn(1, total_patches + 1, config.d_model))
        self.dropout = nn.Dropout(config.dropout)
        self.modality_token_spans: Dict[str, tuple[int, int]] = {}
        offset = 1
        for m in self.modalities:
            n = modality_num_patches[m]
            self.modality_token_spans[m] = (offset, offset + n)
            offset += n

    def forward(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        fused_chunks = []
        for m in self.modalities:
            if m not in inputs:
                raise ValueError(f"Missing modality {m}")
            spectra = inputs[m]
            # Ensure 2D spectra have an explicit channel dimension for Conv2d.
            if not self.patch_embeddings[m].is_1d:
                if spectra.dim() == 3:
                    spectra = spectra.unsqueeze(1)
                elif spectra.dim() == 4 and spectra.size(1) != self.patch_embeddings[m].num_channels:
                    if spectra.size(-1) == self.patch_embeddings[m].num_channels:
                        spectra = spectra.permute(0, 3, 1, 2)
                    else:
                        raise ValueError(
                            f"Expected 2D spectra with {self.patch_embeddings[m].num_channels} channel(s), "
                            f"got shape {tuple(spectra.shape)} for modality {m}"
                        )
            expected_dtype = self.patch_embeddings[m].projection.weight.dtype
            if spectra.dtype != expected_dtype:
                spectra = spectra.to(expected_dtype)
            fused_chunks.append(self.patch_embeddings[m](spectra))

        fused = torch.cat(fused_chunks, dim=1)
        if fused.size(1) != self.total_patches:
            raise ValueError(
                f"Early fusion expected {self.total_patches} patches, got {fused.size(1)}"
            )
        batch = fused.size(0)
        cls_tokens = self.cls_token.expand(batch, -1, -1)
        embeddings = torch.cat((cls_tokens, fused), dim=1)
        embeddings = embeddings + self.position_embeddings
        embeddings = self.dropout(embeddings)
        return embeddings


class SpectraViTModel(ViTPreTrainedModel):
    """ViT model adapted for 1D spectra inputs."""

    config_class = SpectraViTConfig

    def __init__(self, config: SpectraViTConfig, add_pooling_layer: bool = True, patch_dropout_prob: float = 0.0) -> None:
        super().__init__(config)
        self.config = config
        self.embeddings = SpectraEmbeddings(config)
        self.encoder = ViTEncoder(config)
        self.patch_dropout = PatchDropout(prob=patch_dropout_prob, exclude_first_token=True)
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.pooler = ViTPooler(config) if add_pooling_layer else None
        self.post_init()

    def get_input_embeddings(self) -> SpectraPatchEmbeddings:
        return self.embeddings.patch_embeddings

    def forward(
        self,
        spectra: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
    ):
        if spectra is None:
            raise ValueError("You have to specify spectra input")
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)
        expected_dtype = self.embeddings.patch_embeddings.projection.weight.dtype
        if spectra.dtype != expected_dtype:
            spectra = spectra.to(expected_dtype)
        embedding_output = self.embeddings(spectra)
        embedding_output = self.patch_dropout(embedding_output)
        encoder_outputs = self.encoder(
            embedding_output,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        sequence_output = encoder_outputs[0]
        sequence_output = self.layernorm(sequence_output)
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else None
        if not return_dict:
            head_outputs = (sequence_output, pooled_output) if pooled_output is not None else (sequence_output,)
            return head_outputs + encoder_outputs[1:]
        return {
            "last_hidden_state": sequence_output,
            "pooler_output": pooled_output,
            "hidden_states": encoder_outputs.hidden_states,
            "attentions": encoder_outputs.attentions,
        }


class EarlyFusionSpectraViTModel(ViTPreTrainedModel):
    """Single encoder over concatenated patch embeddings from multiple modalities."""

    def __init__(
        self,
        config: ViTConfig,
        seq2seq_config: "SpectraViTSeq2SeqConfig",
        add_pooling_layer: bool = True,
        patch_dropout_prob: float = 0.0,
    ) -> None:
        super().__init__(config)
        self.config = config
        self.embeddings = EarlyFusionSpectraEmbeddings(seq2seq_config)
        self.encoder = ViTEncoder(config)
        self.patch_dropout = PatchDropout(prob=patch_dropout_prob, exclude_first_token=True)
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.pooler = ViTPooler(config) if add_pooling_layer else None
        self.modalities = list(seq2seq_config.modalities or [])
        self.modality_token_spans = self.embeddings.modality_token_spans
        self.post_init()

    def forward(
        self,
        inputs: Dict[str, torch.Tensor] | None = None,
        head_mask: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
    ):
        if inputs is None:
            raise ValueError("You have to specify inputs for early fusion")
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)
        embedding_output = self.embeddings(inputs)
        embedding_output = self.patch_dropout(embedding_output)
        encoder_outputs = self.encoder(
            embedding_output,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        sequence_output = encoder_outputs[0]
        sequence_output = self.layernorm(sequence_output)
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else None
        if not return_dict:
            head_outputs = (sequence_output, pooled_output) if pooled_output is not None else (sequence_output,)
            return head_outputs + encoder_outputs[1:]
        return {
            "last_hidden_state": sequence_output,
            "pooler_output": pooled_output,
            "hidden_states": encoder_outputs.hidden_states,
            "attentions": encoder_outputs.attentions,
        }


class SpectraViTSeq2SeqConfig(PretrainedConfig):
    """Configuration for SpectraViTSeq2Seq."""

    model_type = "spectra_vit_seq2seq"

    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 512,
        n_head: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dropout: float = 0.1,
        max_position_embeddings: int = 512,
        pad_token_id: int = 0,
        patch_size: int = 16,
        image_dim: int = 1,
        image_size: int = 10000,
        patch_dropout_prob: float = 0.0,
        modalities: List[str] | None = None,
        encoders: Dict[str, Dict[str, Any]] | None = None,
        fusion_tokens_per_modality: int = 100,
        fusion_tokens: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(pad_token_id=pad_token_id, **kwargs)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_head = n_head
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.dropout = dropout
        self.max_position_embeddings = max_position_embeddings
        self.modalities = modalities
        self.encoders = encoders or {}
        enc0 = self.encoders.get(self.modalities[0], {}) if self.modalities else {}
        self.patch_size = enc0.get("patch_size", patch_size)
        self.image_dim = enc0.get("image_dim", image_dim)
        self.image_size = enc0.get("image_size", image_size)
        self.patch_dropout_prob = enc0.get("patch_dropout_prob", patch_dropout_prob)
        self.fusion_tokens_per_modality = fusion_tokens_per_modality
        self.fusion_tokens = fusion_tokens
        self.is_encoder_decoder = True

class SpectraViTSeq2SeqBase(PreTrainedModel, GenerationMixin):
    """Shared decoder and utilities for spectra-to-text models."""

    config_class = SpectraViTSeq2SeqConfig

    def __init__(self, config: SpectraViTSeq2SeqConfig) -> None:
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.decoder_pos = nn.Embedding(config.max_position_embeddings, config.d_model)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.n_head,
            dim_feedforward=config.d_model * 4,
            dropout=config.dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=config.num_decoder_layers)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.requires_grad and p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    @staticmethod
    def _generate_square_subsequent_mask(
        sz: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return torch.triu(
            torch.ones((sz, sz), dtype=torch.bool if dtype is None else dtype, device=device),
            diagonal=1,
        )

    def _encode(self, inputs):
        raise NotImplementedError

    def forward(
        self,
        input_ids=None,
        decoder_input_ids: torch.LongTensor | None = None,
        encoder_outputs: torch.Tensor | None = None,
        **kwargs,
    ):
        if encoder_outputs is None:
            if input_ids is None:
                raise ValueError("input_ids or encoder_outputs must be provided")
            enc = self._encode(input_ids)
        else:
            enc = encoder_outputs.last_hidden_state if isinstance(encoder_outputs, BaseModelOutput) else encoder_outputs
        if decoder_input_ids is None:
            raise ValueError("decoder_input_ids must be provided")
        seq_len = decoder_input_ids.size(1)
        decoder_attention_mask = decoder_input_ids.ne(self.config.pad_token_id).long()
        position_ids = (decoder_attention_mask.cumsum(dim=1) - 1).clamp(min=0)
        dec = self.token_embedding(decoder_input_ids) + self.decoder_pos(position_ids)
        tgt_mask = self._generate_square_subsequent_mask(seq_len, device=dec.device)
        tgt_key_padding_mask = decoder_input_ids.eq(self.config.pad_token_id)
        out = self.decoder(
            tgt=dec,
            memory=enc,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        logits = self.lm_head(out)
        return LogitsOutput(logits=logits)

    def prepare_inputs_for_generation(self, decoder_input_ids, **kwargs):
        input_ids = kwargs.get("input_ids")
        encoder_outputs = kwargs.get("encoder_outputs")
        if input_ids is None and encoder_outputs is None:
            raise ValueError("input_ids or encoder_outputs must be provided for generation")
        return {
            "input_ids": input_ids,
            "encoder_outputs": encoder_outputs,
            "decoder_input_ids": decoder_input_ids,
        }

    @torch.no_grad()
    def generate(self, input_ids, **generate_kwargs) -> torch.LongTensor:
        enc = self._encode(input_ids)
        enc_out = BaseModelOutput(last_hidden_state=enc)
        return GenerationMixin.generate(
            self,
            inputs=None,
            encoder_outputs=enc_out,
            **generate_kwargs,
        )

    def get_decoder(self):
        return self.decoder

    @property
    def pad_id(self) -> int:
        return self.config.pad_token_id


class SpectraViTSeq2Seq(SpectraViTSeq2SeqBase):
    """Single-modality spectra-to-text model."""

    def __init__(self, config: SpectraViTSeq2SeqConfig) -> None:
        super().__init__(config)
        vit_cfg = ViTConfig(
            hidden_size=config.d_model,
            num_hidden_layers=config.num_encoder_layers,
            num_attention_heads=config.n_head,
            intermediate_size=config.d_model * 4,
            hidden_dropout_prob=config.dropout,
            attention_probs_dropout_prob=config.dropout,
            patch_size=config.patch_size,
            image_size=config.image_size,
            num_channels=1,
            image_dim=config.image_dim,
        )
        self.encoder = SpectraViTModel(
            vit_cfg,
            add_pooling_layer=False,
            patch_dropout_prob=config.patch_dropout_prob,
        )

    def _encode(self, input_ids: torch.Tensor | Dict[str, torch.Tensor]) -> torch.Tensor:
        if isinstance(input_ids, dict):
            if len(input_ids) != 1:
                raise ValueError(
                    f"SpectraViTSeq2Seq expects a single modality, got {len(input_ids)}"
                )
            spectra = next(iter(input_ids.values()))
        else:
            spectra = input_ids
        enc_dict = self.encoder(spectra, return_dict=True)
        return enc_dict["last_hidden_state"]

    def get_encoder(self):
        return self.encoder


class EarlyFusionSpectraViT(SpectraViTSeq2SeqBase):
    """
    N-modality spectra-to-text model with early fusion.
    Per-modality patch embeddings -> concat token sequences -> single encoder.
    """

    def __init__(self, config: SpectraViTSeq2SeqConfig) -> None:
        super().__init__(config)
        if not config.modalities:
            raise ValueError("modalities must be provided for EarlyFusionSpectraViT")
        self.modalities = list(config.modalities)
        vit_cfg = ViTConfig(
            hidden_size=config.d_model,
            num_hidden_layers=config.num_encoder_layers,
            num_attention_heads=config.n_head,
            intermediate_size=config.d_model * 4,
            hidden_dropout_prob=config.dropout,
            attention_probs_dropout_prob=config.dropout,
            patch_size=config.patch_size,
            image_size=config.image_size,
            num_channels=1,
            image_dim=config.image_dim,
        )
        self.encoder = EarlyFusionSpectraViTModel(
            vit_cfg,
            config,
            add_pooling_layer=False,
            patch_dropout_prob=config.patch_dropout_prob,
        )
        self.modality_token_spans = self.encoder.modality_token_spans

    def _encode(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        if not isinstance(inputs, dict):
            raise ValueError("EarlyFusionSpectraViT expects a dict of modality tensors")
        enc_dict = self.encoder(inputs, return_dict=True)
        return enc_dict["last_hidden_state"]

    def get_encoder(self):
        return self.encoder


class CrossAttentionTokenCompressor(nn.Module):
    """Compress a token sequence into a fixed number of learned summary tokens."""

    def __init__(self, d_model: int, n_head: int, num_tokens: int, dropout: float) -> None:
        super().__init__()
        self.query_tokens = nn.Parameter(torch.randn(1, num_tokens, d_model))
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_head,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.size(0)
        queries = self.query_tokens.expand(batch, -1, -1)
        attn_out, _ = self.attn(queries, x, x, need_weights=False)
        return self.norm(queries + self.dropout(attn_out))


class LateFusionSpectraViT(SpectraViTSeq2SeqBase):
    """
    N-modality spectra-to-text model with late fusion
    per-modality encoders -> concat token sequences -> compress -> decoder.
    """

    def __init__(self, config: SpectraViTSeq2SeqConfig) -> None:
        super().__init__(config)
        self.modalities = list(config.modalities)
        if config.fusion_tokens is None:
            raise ValueError("fusion_tokens must be set for LateFusionSpectraViT")
        self.fusion_tokens = int(config.fusion_tokens)
        if self.fusion_tokens <= 0:
            raise ValueError("fusion_tokens must be > 0")
        encoders = {}
        for m in self.modalities:
            enc_cfg = config.encoders.get(m, {})
            vit_cfg = ViTConfig(
                hidden_size=config.d_model,
                num_hidden_layers=config.num_encoder_layers,
                num_attention_heads=config.n_head,
                intermediate_size=config.d_model * 4,
                hidden_dropout_prob=config.dropout,
                attention_probs_dropout_prob=config.dropout,
                patch_size=enc_cfg.get("patch_size", config.patch_size),
                image_size=enc_cfg.get("image_size", config.image_size),
                num_channels=1,
                image_dim=enc_cfg.get("image_dim", config.image_dim),
            )
            encoders[m] = SpectraViTModel(
                vit_cfg,
                add_pooling_layer=False,
                patch_dropout_prob=enc_cfg.get("patch_dropout_prob", config.patch_dropout_prob),
            )
        self.encoders = nn.ModuleDict(encoders)
        self.compressor = CrossAttentionTokenCompressor(
            d_model=config.d_model,
            n_head=config.n_head,
            num_tokens=self.fusion_tokens,
            dropout=config.dropout,
        )

    def _encode(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        input_ids: dict mapping modality name -> tensor
          e.g. {"H": x_h, "C": x_c, "HSQC": x_hsqc}
        """
        fused_chunks = []
        for m in self.modalities:
            if m not in inputs:
                raise ValueError(f"Missing modality {m}")
            enc_dict = self.encoders[m](inputs[m], return_dict=True)
            x = enc_dict["last_hidden_state"]
            fused_chunks.append(x)

        fused = torch.cat(fused_chunks, dim=1)  # [B, sum Lm, d]
        return self.compressor(fused)

    def get_encoder(self):
        return self.encoders
