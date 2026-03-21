"""
Build a deterministic, multimodal NMR dataset (1H, 13C, HSQC) from aligned parquet chunks.

- Deterministic sample order: parquet files are read in sorted filename order
  (e.g., aligned_chunk_12.parquet, aligned_chunk_13.parquet, ...).
- Dataset is assumed well-organized:
    * 1H length == 10000
    * 13C length == 10000
    * HSQC shape == (512, 512)
    * every row should contain all spectra
  Rows that do not meet these standards are skipped (no extra checks beyond shape/parse).
- Duplicate handling:
    * Key = no_stereo_smiles (RDKit canonical, non-isomeric)
    * If duplicates exist, KEEP ONLY the first occurrence encountered in deterministic traversal order.
- Outputs:
    * spectra.h5 containing datasets:
        - spec_h: (N, 10000) float32
        - spec_c: (N, 10000) float32
        - hsqc:   (N, 512, 512) float32
    * full_index.parquet linking h5_index -> metadata (SMILES, canonical, no_stereo, formula, provenance)
    * train/val/test index parquet files (split done on the final index)

Example:
  python build_multimodal_dataset.py \
    --input_dir /YOUR_PATH_TO/multimodal_spectroscopic_dataset \
    --output_dir /YOUR_PATH_TO_OUTPUT \
    --seed SET_YOUR_SEED_HERE
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
import time
import h5py
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


# -------------------------
# Canonicalization helpers
# -------------------------
def get_canonical_smiles(smi: str, remove_stereo: bool = False) -> Optional[str]:
    """Return RDKit canonical SMILES; optionally drop stereochemistry."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=not remove_stereo, canonical=True)


def smiles_to_formula(smi: str) -> Optional[str]:
    """Return molecular formula for a SMILES string using RDKit."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return rdMolDescriptors.CalcMolFormula(mol)


# -------------------------
# Splitting
# -------------------------
def split_data(
    data: pd.DataFrame,
    seed: int = 42,
    test_frac: float = 0.20,
    val_frac_of_train: float = 0.125, # 0.125 of 0.8 = 0.1 of total, so final split is 70/10/20 train/val/test
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Deterministic split:
      1) train_pool, test = split(data, test_size=test_frac)
      2) train, val = split(train_pool, test_size=val_frac_of_train)
    Returns (train, val, test).
    """
    train_pool, test = train_test_split(
        data, test_size=test_frac, random_state=seed, shuffle=True
    )
    train, val = train_test_split(
        train_pool, test_size=val_frac_of_train, random_state=seed, shuffle=True
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


# -------------------------
# Core builder
# -------------------------
def build_h5_and_index(
    input_dir: Path,
    h5_path: Path,
    index_path: Path,
    *,
    h_len: int = 10000,
    c_len: int = 10000,
    hsqc_shape: Tuple[int, int] = (512, 512),
    limit_one_file: bool = False,
) -> pd.DataFrame:
    """
    Stream through sorted parquet chunks and build:
      - HDF5 datasets: spec_h, spec_c, hsqc
      - Index parquet mapping h5_index to metadata

    Duplicate rule:
      - Key = no_stereo_smiles
      - Keep ONLY the first occurrence encountered (deterministic due to sorted files + row order).

    Prints:
      - Total rows scanned
      - Rows meeting the strict standard (shapes + parseable no_stereo)
      - Duplicates dropped (after no_stereo)
      - Final kept rows (written to HDF5)
    """
    input_dir = Path(input_dir)
    h5_path = Path(h5_path)
    index_path = Path(index_path)

    parquet_files = sorted(input_dir.glob("aligned_chunk_*.parquet"))
    if limit_one_file:
        parquet_files = parquet_files[:1]
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files matched aligned_chunk_*.parquet in {input_dir}")

    # Stats
    total_rows_scanned = 0
    standard_rows_pre_dedup = 0  # meets strict shape standard + parseable no_stereo
    duplicates_dropped = 0
    kept_rows = 0

    # Dedup set (keep first occurrence)
    seen_keys = set()

    # Index rows
    index_rows: List[Dict[str, Any]] = []

    # Create/overwrite HDF5 file
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "w") as h5f:
        # Create extendable datasets (we don't know N upfront)
        h5f.create_dataset(
            "spec_h",
            shape=(0, h_len),
            maxshape=(None, h_len),
            dtype="float32",
            chunks=(1, h_len),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )
        h5f.create_dataset(
            "spec_c",
            shape=(0, c_len),
            maxshape=(None, c_len),
            dtype="float32",
            chunks=(1, c_len),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )
        h5f.create_dataset(
            "hsqc",
            shape=(0, hsqc_shape[0], hsqc_shape[1]),
            maxshape=(None, hsqc_shape[0], hsqc_shape[1]),
            dtype="float32",
            chunks=(1, hsqc_shape[0], hsqc_shape[1]),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )

        ds_h = h5f["spec_h"]
        ds_c = h5f["spec_c"]
        ds_q = h5f["hsqc"]

        for pq in parquet_files:
            df = pd.read_parquet(pq)
            # Deterministic row traversal: preserve parquet row order as-is.
            # (If you ever need extra determinism, you can sort by a stable column here.)

            for row_i, row in tqdm(
                df.iterrows(),
                total=len(df),
                desc=f"Reading {pq.name}",
                leave=False,
            ):
                total_rows_scanned += 1

                smi = row["smiles"]
                no_stereo = get_canonical_smiles(smi, remove_stereo=True)
                if not no_stereo:
                    # Skip if SMILES cannot be parsed (fails standard)
                    continue

                # Strict shape standard (minimal checks; skip if not matching)
                h_arr = np.asarray(row["h_nmr_spectra"], dtype=np.float32)
                c_arr = np.asarray(row["c_nmr_spectra"], dtype=np.float32)
                q_arr = np.stack(row["hsqc_nmr_spectrum"], axis=0).astype(np.float32)

                if h_arr.shape != (h_len,):
                    continue
                if c_arr.shape != (c_len,):
                    continue
                if q_arr.shape != hsqc_shape:
                    continue

                # This row meets the standard before dedup
                standard_rows_pre_dedup += 1

                # Dedup by no_stereo_smiles: keep first occurrence only
                if no_stereo in seen_keys:
                    duplicates_dropped += 1
                    continue
                seen_keys.add(no_stereo)

                # Compute metadata
                can_smiles = get_canonical_smiles(smi, remove_stereo=False)
                # can_smiles should exist if no_stereo exists, but keep it simple:
                if not can_smiles:
                    continue
                formula = smiles_to_formula(no_stereo)

                # Append to HDF5 (aligned by shared h5_index)
                idx = ds_h.shape[0]
                ds_h.resize(idx + 1, axis=0)
                ds_c.resize(idx + 1, axis=0)
                ds_q.resize(idx + 1, axis=0)

                ds_h[idx, :] = h_arr
                ds_c[idx, :] = c_arr
                ds_q[idx, :, :] = q_arr

                kept_rows += 1
                index_rows.append(
                    {
                        "h5_index": idx,
                        "SMILES": smi,
                        "canonical_smiles": can_smiles,
                        "no_stereo_smiles": no_stereo,
                        "formula": formula,
                        "source_file": pq.name,
                        "source_row": int(row_i),
                    }
                )

    # Build index DF and save
    index_df = pd.DataFrame(index_rows)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_df.to_parquet(index_path, index=False)

    # Report counts before/after dedup (as requested)
    print("=== Dataset build report ===")
    print(f"Parquet files (sorted): {len(parquet_files)}")
    print(f"Total rows scanned: {total_rows_scanned}")
    print(f"Rows meeting standard (pre-dedup, i.e., valid shapes + parseable no_stereo): {standard_rows_pre_dedup}")
    print(f"Duplicates dropped by no_stereo_smiles (keep first): {duplicates_dropped}")
    print(f"Rows kept (written to HDF5): {kept_rows}")
    print(f"Index saved to: {index_path}")
    print(f"HDF5 saved to:  {h5_path}")

    return index_df


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(
        description="Build multimodal NMR dataset (spec_h/spec_c/hsqc) into a single HDF5 + index + splits."
    )
    ap.add_argument("--input_dir", type=Path, required=True, help="Directory containing aligned_chunk_*.parquet")
    ap.add_argument("--output_dir", type=Path, required=True, help="Output directory for HDF5 + index + splits")
    ap.add_argument("--seed", type=int, default=3245, help="Random seed for splits")
    ap.add_argument("--limit_one_file", action="store_true", 
                    help="If set, process only the first aligned_chunk_*.parquet (for testing)")
    args = ap.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    h5_path = out_dir / "spectra.h5"
    index_path = out_dir / "full_index.parquet"

    # 1) Build HDF5 + full index ONLY if not already present
    if h5_path.exists() and index_path.exists():
        print("HDF5 + index already exist. Skipping dataset construction.")
        idx_df = pd.read_parquet(index_path)
    else:
        # 1) Build HDF5 + full index (deterministic loading; keep-first dedup)
        idx_df = build_h5_and_index(
            input_dir=args.input_dir,
            h5_path=h5_path,
            index_path=index_path,
            h_len=10000,
            c_len=10000,
            hsqc_shape=(512, 512),
            limit_one_file=args.limit_one_file,
        )

    # 2) Split on the final index
    train_df, val_df, test_df = split_data(idx_df, seed=args.seed)

    train_df.to_parquet(out_dir / "train_index.parquet", index=False)
    val_df.to_parquet(out_dir / "val_index.parquet", index=False)
    test_df.to_parquet(out_dir / "test_index.parquet", index=False)

    print("=== Splits ===")
    print(f"train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")
    print(f"Splits saved under: {out_dir}")
    t1 = time.time()
    print(f"Total processing time: {(t1 - t0) / 60:.2f} minutes")
