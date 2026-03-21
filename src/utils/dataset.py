
from torch.utils.data import Dataset
import pandas as pd
import torch
import h5py
from typing import List, Dict
FORMULA_LEN = 25


class SpectraDataset(Dataset):
    def __init__(
        self,
        index_parquet,
        h5_path,
        transforms,
        tokenizer=None,
        col_name='SMILES',
        modalities: List[str] | None = None,
        formula_as_prefix: bool = False,
    ):
        self.df = pd.read_parquet(index_parquet)
        self.h5_path = h5_path
        self.h5f = None
        self.modalities = modalities or ["spec_h"]
        self.text_col = col_name
        self.transforms = transforms
        self.tokenizer = tokenizer
        self.formula_as_prefix = formula_as_prefix
        self.has_in_multimodal = "in_multimodal" in self.df.columns
        
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if self.h5f is None:
            self.h5f = h5py.File(self.h5_path, "r")
        rec = self.df.iloc[idx]
        i = rec['h5_index']
        spectra: Dict[str, torch.Tensor] = {}
        for mod in self.modalities:
            spec = self.h5f[mod][i]
            spectra[mod] = self.transforms(spec)
        text = str(rec[self.text_col])
        formula = self.tokenizer.encode(rec['formula'])
        
        if self.formula_as_prefix:
            ids = [self.tokenizer.sot_token_id] + [self.tokenizer.encoder["<formula>"]] + formula + [self.tokenizer.encoder["</formula>"]]
            if len(ids) < FORMULA_LEN:
                ids += [self.tokenizer.pad_token_id] * (FORMULA_LEN - len(ids))
            else:
                ids = ids[:FORMULA_LEN]
            
            ids = ids + [self.tokenizer.sot_token_id] + self.tokenizer.encode(text) + [self.tokenizer.eot_token_id]
            # SOT is used twice because generate method will automatically add the first one even given the start ids
            ctx_len = self.tokenizer.context_length
            if len(ids) > ctx_len:
                ids = ids[:ctx_len]
                ids[-1] = self.tokenizer.eot_token_id
            texts = torch.full((ctx_len,), self.tokenizer.pad_token_id, dtype=torch.long)
            texts[: len(ids)] = torch.tensor(ids, dtype=torch.long)
        else:
            token_out = self.tokenizer([text])
            if isinstance(token_out, dict):
                texts = token_out["input_ids"][0]
            else:
                texts = token_out[0]

        if self.has_in_multimodal:
            return spectra, texts, bool(rec["in_multimodal"])
        return spectra, texts
