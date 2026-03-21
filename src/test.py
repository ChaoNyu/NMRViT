import os
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import WandbLogger
from module import NMRModel
from datamodule import NMRSpecData
from hydra import initialize_config_dir, compose
from omegaconf import OmegaConf
import omegaconf
from typing import Optional
import argparse
from utils.dataset import FORMULA_LEN


def count_lines(path: Optional[str]) -> int:
    # base special tokens: <start_of_text>, <end_of_text>, <pad>, <mask>, <unk>
    # plus tokens <formula> and </formula> used for molecular prefixes
    if path is None: return 0
    return sum(1 for _ in open(path, 'r')) + 7

omegaconf.OmegaConf.register_new_resolver("vocab_size_count", lambda p: count_lines(p))


def main():
    parser = argparse.ArgumentParser(
        description="Test an old Hydra run, reapply new overrides"
    )
    parser.add_argument(
        "--resume_dir",
        "-r",
        required=True,
        help="Path to the old run directory (contains .hydra/config.yaml)",
    )
    # Optional non-Hydra test controls
    parser.add_argument(
        "--test_topk",
        type=str,
        default=None,
        help="Top-k list for metrics, e.g. '1,5,10' or '1 3 5'",
    )
    parser.add_argument(
        "--test_num_return",
        type=int,
        default=None,
        help="Number of predictions to generate per sample",
    )
    parser.add_argument(
        "--save_predictions",
        action="store_true",
        help="If set, write generated candidates to predictions.txt after testing.", 
    )
    # everything else after `--resume_dir ...` is treated as Hydra overrides
    args, hydra_overrides = parser.parse_known_args()

    resume_dir = os.path.abspath(args.resume_dir)
    hydra_cfg_dir = os.path.join(resume_dir, ".hydra")
    if not os.path.isdir(hydra_cfg_dir):
        raise FileNotFoundError(f"No .hydra folder in {resume_dir}")

    # 2) ask Hydra to load the old run's config.yaml as the base
    #    then re-apply whatever overrides you passed after --resume_dir
    with initialize_config_dir(config_dir=hydra_cfg_dir, job_name="replay", version_base=None):
        cfg = compose(
            config_name="config",    # Hydra will load <resume_dir>/.hydra/config.yaml
            overrides=hydra_overrides # e.g. ["model.patch_size=100", "data.batch_size=512"]
        )
    cfg.trainer.resume_ckpt = os.path.join(resume_dir, "checkpoints", "best.ckpt")

    # Inject flat test controls into cfg so the model can read them
    # Allow adding new keys temporarily
    OmegaConf.set_struct(cfg, False)
    def _parse_topk(v):
        if v is None:
            return None
        parts = [p for chunk in v.split(',') for p in chunk.strip().split()]
        try:
            out = [int(p) for p in parts if p]
            return out if out else None
        except Exception:
            return None

    parsed_topk = _parse_topk(args.test_topk)
    if parsed_topk is not None:
        cfg.test_topk = parsed_topk
    if args.test_num_return is not None:
        cfg.test_num_return = int(args.test_num_return)
    cfg.save_predictions = bool(args.save_predictions)
    run_name = f"{cfg.logging.time_stamp}"
    log_base = f"{cfg.logging.log_dir}/{cfg.logging.time_stamp}"
    os.makedirs(log_base, exist_ok=True)
    wandb_kwargs = {
        "project": cfg.logging.wandb_project_name,
        "name": run_name,
        "save_dir": log_base,
        "id": run_name,
        "config": OmegaConf.to_container(cfg, resolve=True, enum_to_str=True),
    }
    wandb_group = cfg.logging.get("wandb_group")
    wandb_job_type = cfg.logging.get("wandb_job_type")
    if wandb_group:
        wandb_kwargs["group"] = wandb_group
    if wandb_job_type:
        wandb_kwargs["job_type"] = wandb_job_type
    wb_logger = WandbLogger(**wandb_kwargs)
    if cfg.text.formula_as_prefix:
        cfg.text.context_length = FORMULA_LEN + cfg.text.context_length
        cfg.model.max_position_embeddings = cfg.text.context_length
    dm = NMRSpecData(cfg.data, cfg.text)
    print(f"[Model] Using {NMRModel.__name__} for test set: {cfg.data.test_index}")
    model = NMRModel(cfg)

    trainer = Trainer(
        precision="16-mixed",
        logger=wb_logger,
        log_every_n_steps=25,
    )

    trainer.test(model, dm, ckpt_path=cfg.trainer.resume_ckpt)

    if wb_logger:
        wb_logger.experiment.finish()


if __name__ == "__main__":
    main()
