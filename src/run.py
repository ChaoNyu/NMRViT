import os
from typing import Optional, Tuple
import hydra
import omegaconf
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from datamodule import NMRSpecData
from module import NMRModel
from utils.dataset import FORMULA_LEN


# This part of the code is used to count the number of lines in a file (vocab file) and inject the result into the model config.
def count_lines(path: Optional[str]) -> int:
    # base special tokens: <start_of_text>, <end_of_text>, <pad>, <mask>, <unk>
    # plus tokens <formula> and </formula> used for molecular prefixes
    if path is None:
        return 0
    return sum(1 for _ in open(path, 'r')) + 7

omegaconf.OmegaConf.register_new_resolver("vocab_size_count", lambda p: count_lines(p))


def _configure_run_dir(cfg: DictConfig) -> Tuple[str, str]:
    run_name = f"{cfg.logging.time_stamp}"
    if cfg.trainer.get("resume_dir"):
        resume_dir = cfg.trainer.resume_dir.rstrip("/")
        run_name = os.path.basename(resume_dir)
        if not cfg.trainer.resume_ckpt:
            cfg.trainer.resume_ckpt = os.path.join(resume_dir, "checkpoints", "last.ckpt")
            if not os.path.exists(cfg.trainer.resume_ckpt):
                raise FileNotFoundError(f"Checkpoint not found: {cfg.trainer.resume_ckpt}")
        # Keep logs/checkpoints under the original run directory when resuming.
        log_base = resume_dir
    else:
        log_base = os.path.join(cfg.logging.log_dir, run_name)
        os.makedirs(log_base, exist_ok=True)
    return log_base, run_name


def _build_training_components(cfg: DictConfig):
    if cfg.text.formula_as_prefix:
        cfg.text.context_length = FORMULA_LEN + cfg.text.context_length
        cfg.model.max_position_embeddings = cfg.text.context_length
    dm = NMRSpecData(cfg.data, cfg.text)
    model = NMRModel(cfg)
    monitor = "val/acc"
    mode = "max"
    return dm, model, monitor, mode


@hydra.main(config_path="configs", config_name="config")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    log_base, run_name = _configure_run_dir(cfg)

    wandb_kwargs = {
        "project": cfg.logging.wandb_project_name,
        "name": run_name,
        "save_dir": log_base,
        "id": run_name,
        "resume": "allow",
        "config": OmegaConf.to_container(cfg, resolve=True, enum_to_str=True),
    }
    wandb_group = cfg.logging.get("wandb_group")
    wandb_job_type = cfg.logging.get("wandb_job_type")
    if wandb_group:
        wandb_kwargs["group"] = wandb_group
    if wandb_job_type:
        wandb_kwargs["job_type"] = wandb_job_type

    wb_logger = WandbLogger(**wandb_kwargs)
    dm, model, monitor_metric, monitor_mode = _build_training_components(cfg)

    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(log_base, "checkpoints"),
        filename="best",
        monitor=monitor_metric,
        mode=monitor_mode,
        save_top_k=1,
        save_last=True,
    )
    callbacks = [
        LearningRateMonitor(logging_interval='epoch'),
        checkpoint_callback,
    ]

    trainer = Trainer(
        max_epochs=cfg.trainer.epochs,
        precision="16-mixed",
        logger=wb_logger,
        callbacks=callbacks,
        log_every_n_steps=cfg.trainer.get("log_every_n_steps", 25),
        gradient_clip_val=cfg.opt.grad_clip_norm,
        fast_dev_run=cfg.trainer.fast_dev_run,
        overfit_batches=cfg.trainer.overfit_batches,
    )

    trainer.fit(model, dm, ckpt_path=cfg.trainer.resume_ckpt)

    if wb_logger:
        wb_logger.experiment.finish()

if __name__ == "__main__":
    main()
