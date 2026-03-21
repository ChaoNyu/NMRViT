from __future__ import annotations
from utils.dataset import SpectraDataset
from utils.tokenizer import FileTokenizer
from typing import Optional, Literal
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Compose


Split = Literal["train", "val", "test"]


class BaseNMRDataModule(pl.LightningDataModule):
    def __init__(self, data_cfg):
        super().__init__()
        self.data_cfg = data_cfg
        self.modalities = getattr(self.data_cfg, "modalities", ["spec_h"])

        self.tfm_train = Compose([self._to_tensor, self._normalize_max])
        self.tfm_val = self.tfm_train

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    @staticmethod
    def _to_tensor(x):
        return torch.tensor(x, dtype=torch.float32)

    @staticmethod
    def _normalize_max(t: torch.Tensor) -> torch.Tensor:
        max_val = torch.max(t)
        return t / max_val if max_val.item() > 1e-3 else t

    def setup(self, stage: Optional[str] = None):
        # Optional: subclasses can initialize extra resources here (e.g., tokenizer)
        self._setup_extras()

        self.train_dataset = self._make_dataset("train")
        self.val_dataset = self._make_dataset("val")

        if getattr(self.data_cfg, "test_index", None):
            self.test_dataset = self._make_dataset("test")
        else:
            self.test_dataset = None

    def _setup_extras(self) -> None:
        """Hook for subclasses (tokenizer, caches, etc.)."""
        return None

    def _index_for(self, split: Split) -> str:
        if split == "train":
            return self.data_cfg.train_index
        if split == "val":
            return self.data_cfg.val_index
        # split == "test"
        return self.data_cfg.test_index

    def _tfm_for(self, split: Split):
        return self.tfm_train if split == "train" else self.tfm_val

    def _make_dataset(self, split: Split):
        """Subclasses must implement."""
        raise NotImplementedError

    def _dataloader(self, ds, *, shuffle: bool, drop_last: bool):
        return DataLoader(
            ds,
            batch_size=self.data_cfg.batch_size,
            shuffle=shuffle,
            num_workers=self.data_cfg.num_workers,
            pin_memory=True,
            drop_last=drop_last,
            persistent_workers=True,
        )

    def train_dataloader(self):
        return self._dataloader(self.train_dataset, shuffle=True, drop_last=True)

    def val_dataloader(self):
        return self._dataloader(self.val_dataset, shuffle=False, drop_last=False)

    def test_dataloader(self):
        if self.test_dataset is None:
            raise ValueError("No test dataset provided")
        return self._dataloader(self.test_dataset, shuffle=False, drop_last=False)


class NMRSpecData(BaseNMRDataModule):
    def __init__(self, data_cfg, text_cfg):
        super().__init__(data_cfg)
        self.text_cfg = text_cfg
        self.formula_as_prefix = getattr(self.text_cfg, "formula_as_prefix", False)
        self.tokenizer = None

    def _setup_extras(self) -> None:
        super()._setup_extras()
        self.tokenizer = FileTokenizer(
            self.text_cfg.vocab_file,
            context_length=self.text_cfg.context_length,
            extra_tokens=["<formula>", "</formula>"],
        )

    def _make_dataset(self, split: Split):
        return SpectraDataset(
            index_parquet=self._index_for(split),
            h5_path=self.data_cfg.h5_path,
            transforms=self._tfm_for(split),
            tokenizer=self.tokenizer,
            col_name=self.text_cfg.target_mol_type,
            modalities=self.modalities,
            formula_as_prefix=self.formula_as_prefix,
        )

