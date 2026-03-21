import os
from typing import List, Optional, Union
import regex as re
import torch
import pandas as pd
# https://github.com/rxn4chemistry/rxn-chemutils/blob/main/src/rxn/chemutils/tokenization.py
# H is added to the regex to tokenize molecular formulas
_SMILES_TOKENIZER_RE = re.compile(
    r"(\%\([0-9]{3}\)|\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\||\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>>?|\*|\$|\%[0-9]{2}|[0-9]|H)"
)
# https://stackoverflow.com/q/62691279
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def smiles_split(text: str) -> List[str]:
    """
    Tokenize a SMILES string by the Schwaller-style regex. (the same tokenization used in Schwaller et al. 2019 and Alberts et al. 2024)
    """
    # findall returns all non overlapping matches
    tokens = _SMILES_TOKENIZER_RE.findall(text)
    return tokens


class FileTokenizer:
    def __init__(
        self,
        vocab_file: str,
        context_length: int,
        extra_tokens: Optional[List[str]] | None = None,
    ):
        """
        vocab_file:    path to a .txt file with one token per line
        additional_special_tokens: list of tokens to prepend (e.g. ["<start_of_text>", "<end_of_text>"])
        use tokenizer.encode(text) to get corresponding token IDs, use tokenizer(text) to get padded sequence 
        """
        with open(vocab_file, 'r', encoding='utf-8') as f:
            base_tokens = [line.strip() for line in f if line.strip()]
        self.pad_token = "[PAD]"
        self.unk_token = "[UNK]"
        self.mask_token = "[MASK]"
        specials = [self.pad_token, self.unk_token, self.mask_token]

        extra_tokens = extra_tokens or []
        
        seen = set()
        self.vocab = []
        for tok in specials + base_tokens + list(extra_tokens):
            if tok not in seen:
                seen.add(tok)
                self.vocab.append(tok)
        # add sot and eot
        self.vocab.extend(["<start_of_text>", "<end_of_text>"])
        
        self.encoder = dict(zip(self.vocab, range(len(self.vocab))))
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.vocab_size = len(self.encoder)
        assert self.encoder[self.pad_token] == 0, "PAD must be index 0"
        self.sot_token_id = self.encoder["<start_of_text>"]
        self.eot_token_id = self.encoder["<end_of_text>"]
        self.pad_token_id = self.encoder[self.pad_token]
        self.unk_token_id = self.encoder[self.unk_token]
        self.mask_token_id = self.encoder[self.mask_token]

        self.context_length = context_length
    
    def encode(self, text: str) -> List[int]:
        """Clean, split on whitespace, and map to IDs (unking unknown tokens)."""
        tokens = smiles_split(text)
        return [self.encoder[t] for t in tokens]
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Map IDs back to tokens, drop pads, and re-join."""
        tokens = [self.decoder[i] for i in token_ids]
        tokens = [t for t in tokens if t != self.pad_token]
        if skip_special_tokens:
            tokens = [t for t in tokens if t not in (self.unk_token, "<start_of_text>", "<end_of_text>")]  # UNK is also removed
        return ''.join(tokens)
    
    def __call__(
        self,
        texts: Union[str, List[str]]
    ) -> torch.LongTensor:
        """
        Returns a LongTensor of shape [N, context_length] with pads (and
        optional SOT/EOT) just like SimpleTokenizer did.
        """
        if isinstance(texts, str):
            texts = [texts]
        
        # Preallocate with PAD
        batch = torch.full((len(texts), self.context_length),
                           fill_value=self.pad_token_id,
                           dtype=torch.long)
        
        for i, txt in enumerate(texts):  # txt: single string
            ids = [self.sot_token_id] + self.encode(txt) + [self.eot_token_id]
            
            # truncate / force EOT at end
            if len(ids) > self.context_length:
                ids = ids[:self.context_length]
                ids[-1] = self.eot_token_id
            
            batch[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        
        return batch


def build_vocab_from_parquet(
        parquet_path: str,
        out_vocab_path: str,
        tokenizer_re: re.Pattern = _SMILES_TOKENIZER_RE,
        require_full_match: bool = True,
    ) -> dict:
    """
    Build a tokenizer vocabulary from TWO fixed columns:
      - 'no_stereo_smiles'
      - 'formula'

    Tokenizes every row for both columns, unions tokens into one vocab.
    If `require_full_match` is True, a row/column is skipped when join(tokens) != original string.
    Writes vocab file as one token per line (sorted).
    Returns summary stats.
    """
    df = pd.read_parquet(parquet_path)

    required_cols = ["no_stereo_smiles", "formula"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}. Available: {list(df.columns)}")

    vocab: set[str] = set()

    stats = {
        "parquet_path": parquet_path,
        "out_vocab_path": out_vocab_path,
        "vocab_size": 0,
        "n_total_rows": int(len(df)),
        "require_full_match": require_full_match,
        # per-column counters
        "no_stereo_smiles_used": 0,
        "no_stereo_smiles_skipped_null": 0,
        "no_stereo_smiles_skipped_bad": 0,
        "formula_used": 0,
        "formula_skipped_null": 0,
        "formula_skipped_bad": 0,
    }

    def _process_value(col: str, val) -> None:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            stats[f"{col}_skipped_null"] += 1
            return

        s = str(val)
        toks = tokenizer_re.findall(s)

        if require_full_match and "".join(toks) != s:
            stats[f"{col}_skipped_bad"] += 1
            return

        vocab.update(toks)
        stats[f"{col}_used"] += 1

    for _, row in df.iterrows():
        _process_value("no_stereo_smiles", row["no_stereo_smiles"])
        _process_value("formula", row["formula"])

    os.makedirs(os.path.dirname(out_vocab_path) or ".", exist_ok=True)
    with open(out_vocab_path, "w", encoding="utf-8") as f:
        for tok in sorted(vocab):
            f.write(tok + "\n")

    stats["vocab_size"] = len(vocab)
    return stats

