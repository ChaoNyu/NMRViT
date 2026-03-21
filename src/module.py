import os
from typing import Dict, Optional, Tuple
import torch
from torch import nn
import pytorch_lightning as pl
from utils.optimizer import get_optimizer
from model.vit_spectra_seq2seq import (
    SpectraViTSeq2Seq,
    EarlyFusionSpectraViT,
    LateFusionSpectraViT,
    SpectraViTSeq2SeqConfig,
)
from transformers import get_cosine_schedule_with_warmup
from utils.smiles import canonicalize_smiles
from utils.dataset import FORMULA_LEN


class NMRModel(pl.LightningModule):
    """
    __init__: set up hyperparameters, model, loss
    forward: used in .training_step, .validation_step, and also for .predict() if you implement predict_step
    training_step: for one batch, forward -> loss -> log. Return loss. Use self.log() to log scalars.
    validation_step: for one batch, forward -> loss -> log. Use self.log() to log scalars.
    configure_optimizers: set up optimizer and scheduler. Return optimizer, scheduler.

    """
    def __init__(self, args):
        super().__init__()
        self.args = args
        cfg = SpectraViTSeq2SeqConfig(
            vocab_size=args.model.vocab_size,
            d_model=args.model.d_model,
            n_head=args.model.n_head,
            num_encoder_layers=args.model.num_encoder_layers,
            num_decoder_layers=args.model.num_decoder_layers,
            dropout=args.model.dropout,
            max_position_embeddings=args.model.max_position_embeddings,
            pad_token_id=args.model.pad_token_id,
            patch_size=getattr(args.model, "patch_size", 16),
            image_dim=getattr(args.model, "image_dim", 1),  # 1D or 2D spectra
            image_size=getattr(args.model, "image_size", 10000),
            patch_dropout_prob=getattr(args.model, "patch_dropout_prob", 0.0),
            modalities=getattr(args.model, "modalities", ["spec_h"]),
            encoders=getattr(args.model, "encoders", None),
            fusion_tokens_per_modality=getattr(args.model, "fusion_tokens_per_modality", 100),
            fusion_tokens=getattr(args.model, "fusion_tokens", None),
        )
        fusion = getattr(args.model, "fusion", "late")
        fusion = fusion.lower() if isinstance(fusion, str) else "late"
        self.fusion = fusion
        if len(cfg.modalities) > 1:
            if fusion in {"early"}:
                self.model = EarlyFusionSpectraViT(cfg)
            else:
                self.model = LateFusionSpectraViT(cfg)
        else:
            self.model = SpectraViTSeq2Seq(cfg)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=cfg.pad_token_id, label_smoothing=0.1)

        ckpt_path = getattr(args.model, "checkpoint", None)
        if ckpt_path:
            if not os.path.isfile(ckpt_path):
                raise FileNotFoundError(f"Fine-tune checkpoint not found: {ckpt_path}")
            state = torch.load(ckpt_path, map_location="cpu")
            state = state.get("state_dict", state)
            model_state = {
                k[len("model."):]: v
                for k, v in state.items()
                if k.startswith("model.")
            }
            missing, unexpected = self.model.load_state_dict(model_state or state, strict=False)
            if missing:
                print(f"[FineTune] Missing keys when loading checkpoint: {missing}")
            if unexpected:
                print(f"[FineTune] Unexpected keys when loading checkpoint: {unexpected}")
        
        self.val_correct = 0
        self.val_canonical_correct = 0
        self.val_total = 0
        train_loss_log_mode = str(getattr(args.trainer, "train_loss_log_mode", "step")).lower()
        if train_loss_log_mode not in {"step", "epoch", "both"}:
            raise ValueError(
                f"Unknown trainer.train_loss_log_mode={train_loss_log_mode}. "
                "Expected one of: step, epoch, both."
            )
        self.train_loss_log_mode = train_loss_log_mode
        # testing configuration and metrics
        # Configure top-k metrics list and number of returned predictions.
        # Supports flat CLI flags (args.test_topk, args.test_num_return) and
        # optional nested Hydra-like (args.test.topk, args.test.num_return).
        # Defaults: topk=[1,5,10], num_return=max(topk)
        default_topk = [1, 5, 10]
        cfg_topk = getattr(args, "test_topk", None)
        cfg_num_return = getattr(args, "test_num_return", None)
        if cfg_topk is None:
            test_cfg = getattr(args, "test", None)
            if test_cfg is not None:
                cfg_topk = getattr(test_cfg, "topk", None)
                if cfg_num_return is None:
                    cfg_num_return = getattr(test_cfg, "num_return", None)

        parsed_topk = cfg_topk if cfg_topk else default_topk
        # Sanitize and sort unique K values
        self.test_topk = sorted({int(k) for k in parsed_topk if int(k) > 0}) or default_topk
        # Ensure we return enough sequences for max-K; fall back to max(topk) if not provided
        self.test_num_return = int(cfg_num_return) if cfg_num_return is not None else max(self.test_topk)
        # Accumulators
        self.test_total = 0
        self.correct_topk = {k: 0 for k in self.test_topk}
        # store raw generated sequences for optional analysis/saving
        self._saved_predictions = []

    def forward(self, input_ids, text, **kwargs) -> Dict[str, torch.Tensor]:
        return self.model(
            input_ids=input_ids,
            decoder_input_ids=text,
            **kwargs,
        )

    def _decode_until_eot(
        self, ids: torch.Tensor, eot_token_id: int, tokenizer
    ) -> str:
        """Decode IDs up to the first EOT token, optionally skipping a prefix."""
        ids = ids.cpu().tolist()
        if eot_token_id in ids:
            ids = ids[: ids.index(eot_token_id)]
        return tokenizer.decode(ids, skip_special_tokens=True)

    @staticmethod
    def _unpack_batch_basic(batch: Tuple) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        if not isinstance(batch, (tuple, list)) or len(batch) < 2:
            raise ValueError(
                "Expected batch to be a tuple/list with at least (spectra, text). "
                f"Got type={type(batch)}."
            )
        spectra, text = batch[0], batch[1]
        return spectra, text

    def _count_canonical_matches(
        self,
        preds: torch.Tensor,
        labels: torch.Tensor,
        eot_token_id: int,
        tokenizer,
        prefix_lens=0,
    ) -> int:
        """Return the number of examples with matching canonical SMILES.

        Predictions and labels are decoded up to the first ``eot_token_id`` so
        that different sequence lengths do not affect the comparison. Invalid
        SMILES strings are ignored so that two invalid strings don't count as a
        match.
        """

        matches = 0
        batch_size = preds.size(0)
        for i in range(batch_size):
            pred_smiles = self._decode_until_eot(preds[i][prefix_lens:], eot_token_id, tokenizer)
            true_smiles = self._decode_until_eot(labels[i][prefix_lens:], eot_token_id, tokenizer)
            pred_canonical = canonicalize_smiles(pred_smiles)
            true_canonical = canonicalize_smiles(true_smiles)
            # only count as match when the prediction canonicalization succeeds
            # and equals the canonical target
            if pred_canonical != "" and pred_canonical == true_canonical:
                matches += 1
        return matches

    def training_step(self, batch: Tuple, batch_idx: int) -> torch.Tensor:
        spectra, text = self._unpack_batch_basic(batch)
        decoder_input = text[:, :-1]
        labels = text[:, 1:].clone()
        if getattr(self.trainer.datamodule, "formula_as_prefix", False):
            labels[:, :FORMULA_LEN] = self.model.pad_id
        out = self(spectra, decoder_input)
        logits = out["logits"]
        loss = self.loss_fn(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        log_on_step = self.train_loss_log_mode in {"step", "both"}
        log_on_epoch = self.train_loss_log_mode in {"epoch", "both"}
        self.log("train/loss", loss, on_step=log_on_step, on_epoch=log_on_epoch)
        return loss

    def validation_step(self, batch: Tuple, batch_idx: int):
        spectra, text = self._unpack_batch_basic(batch)
        decoder_input = text[:, :-1]
        labels = text[:, 1:].clone() # shape: [batch_size, seq_len - 1]
        if getattr(self.trainer.datamodule, "formula_as_prefix", False):
            labels[:, :FORMULA_LEN] = self.model.pad_id
            prefix_len = FORMULA_LEN
        else:
            prefix_len = 0
        out = self(spectra, decoder_input)
        logits = out["logits"] # shape: [batch_size, seq_len - 1, vocab_size]. decoder_input shape: [batch_size, seq_len - 1]
        loss = self.loss_fn(logits.reshape(-1, logits.size(-1)), labels.reshape(-1)) # loss_fn: ignore pad tokens (0) decided by labels
        preds = logits.argmax(dim=-1)
        mask = labels != self.model.pad_id
        correct_tokens = (preds == labels) | (~mask)
        self.val_correct += correct_tokens.all(dim=-1).sum().item()
        self.val_total += correct_tokens.size(0)
        tokenizer = self.trainer.datamodule.tokenizer
        eot_id = tokenizer.eot_token_id
        self.val_canonical_correct += self._count_canonical_matches(
            preds, labels, eot_id, tokenizer, prefix_len
        )

        self.log("val/loss", loss, on_step=False, on_epoch=True)

    def on_validation_epoch_end(self):
        if self.val_total > 0:
            acc = self.val_correct / self.val_total
            relaxed = self.val_canonical_correct / self.val_total
            self.log_dict({"val/acc": acc, "val/relaxed_acc": relaxed}, on_step=False, on_epoch=True)
        else:
            self.log_dict({"val/acc": 0.0, "val/relaxed_acc": 0.0}, on_step=False, on_epoch=True)

        # reset for next epoch
        self.val_correct = 0
        self.val_canonical_correct = 0
        self.val_total = 0

    def test_step(self, batch: Tuple, batch_idx: int):
        spectra, text = self._unpack_batch_basic(batch)
        tokenizer = self.trainer.datamodule.tokenizer
        # Ensure we generate at least as many sequences as the largest top-k
        num_return = max(self.test_num_return, max(self.test_topk))
        first_modal = next(iter(spectra.values()))
        if getattr(self.trainer.datamodule, "formula_as_prefix", False):
            start_ids = text[:, 1:FORMULA_LEN + 1].clone() # + 1 to add <start_of_text> token
            prefix_lens = FORMULA_LEN
        else:
            start_ids = torch.full(
                (first_modal.size(0), 1),
                tokenizer.sot_token_id,
                dtype=torch.long,
                device=first_modal.device,
            )
            prefix_lens = 0
        gen_ids = self.model.generate(
            input_ids=spectra,
            decoder_input_ids=start_ids,
            bos_token_id=tokenizer.sot_token_id,
            max_length=self.args.text.context_length,
            num_beams=num_return,
            num_return_sequences=num_return,
        )
        batch_size = first_modal.size(0)
        gen_ids = gen_ids.view(batch_size, num_return, -1)
        eot_id = tokenizer.eot_token_id if hasattr(tokenizer, "eot_token_id") else 2
        for i in range(batch_size):
            true_raw = self._decode_until_eot(text[i][prefix_lens:], eot_id, tokenizer)
            true_smiles = canonicalize_smiles(true_raw)
            raw_preds = [
                self._decode_until_eot(gen_ids[i, j][prefix_lens:], eot_id, tokenizer)
                for j in range(num_return)
            ]
            preds = [canonicalize_smiles(p) for p in raw_preds]
            if bool(getattr(self.args, "save_predictions", False)):
                self._saved_predictions.append([true_smiles] + raw_preds)

            # Update metrics for arbitrary top-k values
            for k in self.test_topk:
                k_slice = preds[:k]
                self.correct_topk[k] += int(true_smiles in k_slice)

            self.test_total += 1

    def on_test_epoch_end(self):
        metrics = {}
        if self.test_total > 0:
            for k in self.test_topk:
                metrics[f"test/top{k}"] = self.correct_topk[k] / self.test_total
        else:
            for k in self.test_topk:
                metrics[f"test/top{k}"] = 0.0
        self.log_dict(metrics)
        if bool(getattr(self.args, "save_predictions", False)) and self._saved_predictions:
            if hasattr(self.trainer, "log_dir") and self.trainer.log_dir is not None:
                log_dir = self.trainer.log_dir
            else:
                log_dir = "."
            save_path = os.path.join(log_dir, "predictions.txt")
            with open(save_path, "w") as f:
                for preds in self._saved_predictions:
                    f.write("\t".join(preds) + "\n")

    def configure_optimizers(self):
        optimizer = get_optimizer(self.model, self.args.opt)

        # Constant LR: no scheduler (lr stays at args.lr)
        if self.args.opt.lr_scheduler.lower() == "const":
            return optimizer

        # Cosine LR: decay from base_lr → 0 over total_steps
        elif self.args.opt.lr_scheduler.lower() == "cosine":
            total_steps = self.trainer.estimated_stepping_batches
            warmup_ratio = getattr(self.args.opt, "warmup_ratio", None)
            if warmup_ratio is not None:
                warmup_ratio = float(warmup_ratio)
                if warmup_ratio < 0.0 or warmup_ratio >= 1.0:
                    raise ValueError("opt.warmup_ratio must be in [0, 1).")
                warmup_steps = int(total_steps * warmup_ratio)
                if warmup_ratio > 0.0:
                    warmup_steps = max(1, warmup_steps)
            else:
                warmup_steps = int(self.args.opt.warmup_steps)
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
                num_cycles=0.5,
                last_epoch=-1,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "step",    # call scheduler.step() every training step
                    "frequency": 1
                }
            }

        else:
            raise ValueError(f"Unknown lr_scheduler: {self.args.opt.lr_scheduler}")
