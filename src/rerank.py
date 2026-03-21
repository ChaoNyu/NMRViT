"""
Rerank generated candidate molecules using CSTShift predictions and experimental spectra.

- Assumed inputs:
    * CSTShift prediction CSVs
      - single-atom mode (`C` or `H`): one CSV with per-candidate predicted shifts
      - dual-atom mode (`CH`): one C CSV and one H CSV with per-atom predicted shifts
    * a dataset directory containing `spectra.h5` and usually `test_index.parquet`
    * a candidate SMILES CSV with `mol_id` and `smiles` columns
- Modes:
    * `C` or `H`: rerank candidates against the corresponding 1D spectrum (`spec_c` or `spec_h`)
      using the local-evidence score
    * `CH`: reconstruct predicted C-H pairs from CSTShift atom predictions and rerank against the
      HSQC matrix using the 2D local-evidence score
- Output:
    * a reranked prediction table with columns `target_index`, `target`, `prediction`
    * optional CSV saved with `--save-path`
    * printed top-1 and top-k rerank accuracy summary

Single-atom example:
  python3 src/rerank.py \
    --shift-csv /path/to/loss_test.csv \
    --spectra-files-path /path/to/dataset/ \
    --prediction-smiles-path /path/to/smiles.csv \
    --atom-type C \
    --top-k 5 \
    --save-path /path/to/reranked_predictions.csv

Dual-atom CH example:
  python3 src/rerank.py \
    --atom-type CH \
    --shift-csv-c /path/to/loss_test_c.csv \
    --shift-csv-h /path/to/loss_test_h.csv \
    --spectra-files-path /path/to/dataset/ \
    --prediction-smiles-path /path/to/smiles.csv \
    --top-k 5 \
    --save-path /path/to/reranked_predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
import pandas as pd


def _grid_for_atom_type(atom_type: str, length: int) -> np.ndarray:
    atom_type = atom_type.upper()
    if atom_type == "C":
        start_ppm = 230.0
        end_ppm = -20.0
    elif atom_type == "H":
        start_ppm = 10.0
        end_ppm = -2.0
    else:
        raise ValueError("atom_type must be 'C' or 'H'")
    if length <= 1:
        return np.asarray([start_ppm], dtype=np.float32)
    step_ppm = (start_ppm - end_ppm) / float(length - 1)
    return start_ppm - step_ppm * np.arange(length, dtype=np.float32)


def _resolve_spectrum_source(
    spectra_h5: h5py.File,
    atom_type: str,
) -> h5py.Dataset:
    """
    Returns the 1D dataset used for single-atom scoring.
    """
    atom_key = f"spec_{atom_type.lower()}"
    if atom_key not in spectra_h5:
        raise KeyError(f"`{atom_key}` is required in spectra.h5 for atom_type={atom_type}.")
    return spectra_h5[atom_key]


def _default_window_ppm(atom_type: str) -> float:
    return 1.5 if atom_type.upper() == "C" else 0.25


def _normalize_max(x: np.ndarray) -> np.ndarray:
    """
    Match datamodule normalization:
      return x / max(x) if max(x) > 1e-3 else x
    """
    max_val = float(np.max(x))
    return x / max_val if max_val > 1e-3 else x


def local_evidence_score(
    spectrum_1d: np.ndarray,
    pred_shifts: np.ndarray,
    atom_type: str = "C",
    eps: float = 1e-12,
) -> float:
    """
    Local-evidence score: average local spectrum intensity around each predicted shift.
    """
    y = np.asarray(spectrum_1d, dtype=np.float32).reshape(-1)
    L = y.size
    if L == 0:
        return float("-inf")

    s = np.asarray(pred_shifts, dtype=np.float32).reshape(-1)
    if s.size == 0:
        return float("-inf")

    atom_type = atom_type.upper()
    if atom_type not in ("C", "H"):
        raise ValueError("atom_type must be 'C' or 'H'")

    window_ppm = _default_window_ppm(atom_type)

    grid = _grid_for_atom_type(atom_type=atom_type, length=L)

    y = _normalize_max(y)

    diff = grid[None, :] - s[:, None]
    inv_w = 1.0 / float(window_ppm)
    K = np.exp(-0.5 * (diff * inv_w) ** 2).astype(np.float32)

    num = K @ y
    den = K.sum(axis=1) + eps
    evidence = num / den
    return float(evidence.mean())


def hsqc_local_evidence_score(
    hsqc_matrix: np.ndarray,
    pred_pairs: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """
    2D local-evidence score on HSQC matrix for reconstructed (C_shift, H_shift) pairs.
    """
    mat = np.asarray(hsqc_matrix, dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D HSQC matrix, got shape {mat.shape}")
    if mat.size == 0:
        return float("-inf")

    pairs = np.asarray(pred_pairs, dtype=np.float32).reshape(-1, 2)
    if pairs.size == 0:
        return float("-inf")

    mat = np.clip(mat, 0.0, None)
    mat = mat ** np.float32(0.3)

    window_ppm_c = _default_window_ppm("C")
    window_ppm_h = _default_window_ppm("H")

    mat = _normalize_max(mat)
    c_grid = _grid_for_atom_type(atom_type="C", length=mat.shape[0])
    h_grid = _grid_for_atom_type(atom_type="H", length=mat.shape[1])

    inv_wc = 1.0 / float(window_ppm_c)
    inv_wh = 1.0 / float(window_ppm_h)

    scores: list[float] = []
    for c_ppm, h_ppm in pairs:
        kc = np.exp(-0.5 * ((c_grid - c_ppm) * inv_wc) ** 2).astype(np.float32)
        kh = np.exp(-0.5 * ((h_grid - h_ppm) * inv_wh) ** 2).astype(np.float32)
        kernel = kc[:, None] * kh[None, :]
        num = float(np.sum(kernel * mat))
        den = float(np.sum(kernel)) + eps
        scores.append(num / den)

    return float(np.mean(scores)) if scores else float("-inf")
def canonical_smiles(smiles: str) -> str | None:
    """Return canonical RDKit SMILES or None if invalid."""
    if not isinstance(smiles, str) or smiles == "":
        return None
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def evaluate_rerank_accuracy(reranked_df: pd.DataFrame, top_k: int = 5) -> dict[str, float]:
    """
    Evaluate Top-1 and Top-K accuracy for reranked predictions.

    reranked_df: DataFrame with columns ['target_index', 'target', 'prediction']
    top_k: K for Top-K accuracy
    """
    n_total = 0
    top1_correct = 0
    topk_correct = 0

    for row in reranked_df.itertuples(index=False):
        target_cano = canonical_smiles(row.target)
        if target_cano is None:
            continue

        preds = row.prediction.split()
        preds_cano = [canonical_smiles(smi) for smi in preds[:top_k]]
        preds_cano = [smi for smi in preds_cano if smi is not None]

        n_total += 1

        if len(preds_cano) > 0 and preds_cano[0] == target_cano:
            top1_correct += 1
        if target_cano in preds_cano:
            topk_correct += 1

    return {
        "top1_acc": top1_correct / n_total if n_total > 0 else 0.0,
        f"top{top_k}_acc": topk_correct / n_total if n_total > 0 else 0.0,
        "n_total": float(n_total),
    }


def _attach_target_and_rank(df: pd.DataFrame, mol_id_col: str) -> pd.DataFrame:
    mol_id = df[mol_id_col].astype(str)
    out = df.copy()
    out["target_local_index"] = pd.to_numeric(
        mol_id.str.extract(r"target_(\d+)$")[0], errors="coerce"
    ).astype("Int64")
    out["rank"] = pd.to_numeric(
        mol_id.str.extract(r"rank_(\d+)_target_")[0], errors="coerce"
    ).astype("Int64")

    if out["target_local_index"].isna().any() or out["rank"].isna().any():
        bad = out[out["target_local_index"].isna() | out["rank"].isna()].head(5)[mol_id_col].tolist()
        raise ValueError(f"Unexpected MOL_ID/mol_id format. Examples: {bad}")

    out["target_local_index"] = out["target_local_index"].astype(int)
    out["rank"] = out["rank"].astype(int)
    return out


def _shift_by_atom_index(df: pd.DataFrame) -> dict[int, float]:
    if df.empty:
        return {}
    if "ATOM_INDEX" not in df.columns or "PROP_PRED" not in df.columns:
        raise KeyError("Expected columns `ATOM_INDEX` and `PROP_PRED` in CSTShift CSV.")

    tmp = df[["ATOM_INDEX", "PROP_PRED"]].copy()
    tmp["ATOM_INDEX"] = pd.to_numeric(tmp["ATOM_INDEX"], errors="coerce")
    tmp["PROP_PRED"] = pd.to_numeric(tmp["PROP_PRED"], errors="coerce")
    tmp = tmp.dropna(subset=["ATOM_INDEX", "PROP_PRED"])
    if tmp.empty:
        return {}
    dup = tmp["ATOM_INDEX"].duplicated(keep=False)
    if dup.any():
        bad = sorted(tmp.loc[dup, "ATOM_INDEX"].astype(int).unique().tolist())
        raise ValueError(
            "Duplicate ATOM_INDEX detected in CSTShift predictions for one candidate: "
            f"{bad[:10]}{'...' if len(bad) > 10 else ''}"
        )
    return {int(k): float(v) for k, v in zip(tmp["ATOM_INDEX"], tmp["PROP_PRED"])}


def _reconstruct_hsqc_pairs_from_candidate(
    pred_smiles: str,
    shifts_c_df: pd.DataFrame,
    shifts_h_df: pd.DataFrame,
) -> np.ndarray:
    """
    Reconstruct HSQC (C_ppm, H_ppm) peaks from per-atom CSTShift predictions.
    Uses ATOM_INDEX on explicit-H RDKit molecules and direct C-H bonds.
    """
    if not isinstance(pred_smiles, str) or not pred_smiles:
        return np.zeros((0, 2), dtype=np.float32)

    c_by_idx = _shift_by_atom_index(shifts_c_df)
    h_by_idx = _shift_by_atom_index(shifts_h_df)
    if not c_by_idx or not h_by_idx:
        return np.zeros((0, 2), dtype=np.float32)

    from rdkit import Chem

    mol = Chem.MolFromSmiles(pred_smiles)
    if mol is None:
        return np.zeros((0, 2), dtype=np.float32)
    mol = Chem.AddHs(mol)

    pairs: list[tuple[float, float]] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 1:
            continue
        h_idx = atom.GetIdx()
        h_shift = h_by_idx.get(h_idx)
        if h_shift is None:
            continue

        for nei in atom.GetNeighbors():
            if nei.GetAtomicNum() != 6:
                continue
            c_shift = c_by_idx.get(nei.GetIdx())
            if c_shift is None:
                continue
            pairs.append((c_shift, h_shift))

    if not pairs:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(pairs, dtype=np.float32)


def rerank(
    shift_csv: Path,
    prediction_smiles_path: Path,
    spectra_files_path: Path,
    test_index_path: Path | None,
    scoring_function: Callable[[np.ndarray, np.ndarray], float],
    atom_type: str = "C",
    scoring_order: str = "desc",
) -> pd.DataFrame:
    """Single-atom rerank (C or H)."""
    shifts = pd.read_csv(shift_csv)
    prediction_smiles = pd.read_csv(prediction_smiles_path)

    spectra_h5 = h5py.File(spectra_files_path / "spectra.h5", "r")
    spec_dataset = _resolve_spectrum_source(
        spectra_h5=spectra_h5,
        atom_type=atom_type,
    )
    resolved_test_index = test_index_path if test_index_path is not None else (spectra_files_path / "test_index.parquet")
    spec_df = pd.read_parquet(resolved_test_index).reset_index(drop=True)
    if "h5_index" not in spec_df.columns:
        raise KeyError(f"`h5_index` column is missing in test index file: {resolved_test_index}")

    shifts = _attach_target_and_rank(shifts, mol_id_col="MOL_ID")

    target_map_local = spec_df["no_stereo_smiles"] if "no_stereo_smiles" in spec_df.columns else pd.Series([None] * len(spec_df))
    shifts["target_smiles"] = shifts["target_local_index"].map(target_map_local)

    pred_map = prediction_smiles.set_index("mol_id")["smiles"]
    shifts["pred_smiles"] = shifts["MOL_ID"].map(pred_map)
    shifts = shifts.dropna(subset=["pred_smiles"])

    rerank_rows: list[dict[str, str | int]] = []
    reverse = scoring_order.lower() in {"desc", "decreasing", "high", "higher", "max"}

    for local_idx, row in spec_df.iterrows():
        target_h5_idx = int(row["h5_index"])
        spec = np.asarray(spec_dataset[target_h5_idx])

        df_t = shifts[shifts["target_local_index"] == local_idx]
        if df_t.empty:
            rerank_rows.append(
                {
                    "target_index": target_h5_idx,
                    "target": row["no_stereo_smiles"] if "no_stereo_smiles" in row else None,
                    "prediction": "",
                }
            )
            continue

        tgt = (
            df_t["target_smiles"].iloc[0]
            if "target_smiles" in df_t.columns
            else (row["no_stereo_smiles"] if "no_stereo_smiles" in row else None)
        )

        cand_scores: list[tuple[float, int, str]] = []
        for (rank, pred_smiles), g in df_t.groupby(["rank", "pred_smiles"], sort=True):
            pred_shifts = g["PROP_PRED"].to_numpy(dtype=float)
            score = scoring_function(spec, pred_shifts)
            cand_scores.append((score, int(rank), pred_smiles))

        if reverse:
            cand_scores.sort(key=lambda x: (-x[0], x[1]))
        else:
            cand_scores.sort(key=lambda x: (x[0], x[1]))

        pred_string = " ".join([smi for _, _, smi in cand_scores])

        rerank_rows.append(
            {
                "target_index": target_h5_idx,
                "target": tgt,
                "prediction": pred_string,
            }
        )

    spectra_h5.close()
    return pd.DataFrame(rerank_rows, columns=["target_index", "target", "prediction"])


def rerank_ch(
    shift_csv_c: Path,
    shift_csv_h: Path,
    prediction_smiles_path: Path,
    spectra_files_path: Path,
    test_index_path: Path | None,
) -> pd.DataFrame:
    """
    Dual-atom rerank using HSQC only.
    For each candidate, reconstruct (C_ppm, H_ppm) pairs and score with 2D local evidence.
    """
    shifts_c = _attach_target_and_rank(pd.read_csv(shift_csv_c), mol_id_col="MOL_ID")
    shifts_h = _attach_target_and_rank(pd.read_csv(shift_csv_h), mol_id_col="MOL_ID")
    prediction_smiles = _attach_target_and_rank(pd.read_csv(prediction_smiles_path), mol_id_col="mol_id")

    resolved_test_index = test_index_path if test_index_path is not None else (spectra_files_path / "test_index.parquet")
    spec_df = pd.read_parquet(resolved_test_index).reset_index(drop=True)
    if "h5_index" not in spec_df.columns:
        raise KeyError(f"`h5_index` column is missing in test index file: {resolved_test_index}")

    spectra_h5 = h5py.File(spectra_files_path / "spectra.h5", "r")
    if "hsqc" not in spectra_h5:
        raise KeyError("`hsqc` is required in spectra.h5 for CH mode.")

    rerank_rows: list[dict[str, str | int]] = []

    for local_idx, row in spec_df.iterrows():
        target_h5_idx = int(row["h5_index"])
        target_smiles = row["no_stereo_smiles"] if "no_stereo_smiles" in row else None
        hsqc_spec = np.asarray(spectra_h5["hsqc"][target_h5_idx], dtype=np.float32)

        cand_df = prediction_smiles[
            prediction_smiles["target_local_index"] == local_idx
        ][["rank", "mol_id", "smiles"]].copy()
        if cand_df.empty:
            rerank_rows.append(
                {
                    "target_index": target_h5_idx,
                    "target": target_smiles,
                    "prediction": "",
                }
            )
            continue

        cand_df = cand_df.rename(columns={"smiles": "pred_smiles"})

        c_target = shifts_c[shifts_c["target_local_index"] == local_idx]
        h_target = shifts_h[shifts_h["target_local_index"] == local_idx]
        hsqc_scores: dict[tuple[int, str], float] = {}
        keys: list[tuple[int, str]] = []

        for cand in cand_df.itertuples(index=False):
            key = (int(cand.rank), str(cand.pred_smiles))
            keys.append(key)
            c_part = c_target[c_target["MOL_ID"] == str(cand.mol_id)]
            h_part = h_target[h_target["MOL_ID"] == str(cand.mol_id)]
            pred_pairs = _reconstruct_hsqc_pairs_from_candidate(
                pred_smiles=str(cand.pred_smiles),
                shifts_c_df=c_part,
                shifts_h_df=h_part,
            )
            hsqc_scores[key] = hsqc_local_evidence_score(
                hsqc_matrix=hsqc_spec,
                pred_pairs=pred_pairs,
            )

        cand_scores: list[tuple[float, int, str]] = []
        for key in keys:
            rank, pred_smiles = key
            cand_scores.append((hsqc_scores.get(key, float("nan")), rank, pred_smiles))

        cand_scores.sort(key=lambda x: (-x[0], x[1]))
        pred_string = " ".join([smi for _, _, smi in cand_scores])

        rerank_rows.append(
            {
                "target_index": target_h5_idx,
                "target": target_smiles,
                "prediction": pred_string,
            }
        )

    spectra_h5.close()
    return pd.DataFrame(rerank_rows, columns=["target_index", "target", "prediction"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rerank candidates using CSTShift predictions and spectra.")

    parser.add_argument(
        "--atom-type",
        type=str,
        default="C",
        choices=["C", "H", "CH"],
        help="Atom type to use: C, H, or CH (dual rerank).",
    )

    parser.add_argument(
        "--shift-csv",
        type=Path,
        default=None,
        help="Path to loss_test.csv from CSTShift (single-atom mode).",
    )
    parser.add_argument(
        "--shift-csv-c",
        type=Path,
        default=None,
        help="Path to C loss_test.csv from CSTShift (CH mode).",
    )
    parser.add_argument(
        "--shift-csv-h",
        type=Path,
        default=None,
        help="Path to H loss_test.csv from CSTShift (CH mode).",
    )

    parser.add_argument(
        "--spectra-files-path",
        type=Path,
        required=True,
        help="Folder containing spectra.h5 and test_index.parquet.",
    )
    parser.add_argument(
        "--prediction-smiles-path",
        type=Path,
        required=True,
        help="CSV with columns mol_id, smiles, target_smiles.",
    )
    parser.add_argument(
        "--test-index-path",
        type=Path,
        default=None,
        help="Optional test index parquet. Defaults to <spectra-files-path>/test_index.parquet.",
    )
    parser.add_argument(
        "--scoring-order",
        type=str,
        default="desc",
        choices=["desc", "asc"],
        help="Sort order for single-atom mode. 'desc' = higher is better.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="K for top-k accuracy.",
    )
    parser.add_argument(
        "--save-path",
        type=Path,
        default=None,
        help="Optional path to save reranked predictions CSV.",
    )
    args = parser.parse_args()

    if args.atom_type in {"C", "H"}:
        if args.shift_csv is None:
            raise ValueError("--shift-csv is required when --atom-type is C or H")
    else:
        if args.shift_csv_c is None or args.shift_csv_h is None:
            raise ValueError("--shift-csv-c and --shift-csv-h are required when --atom-type is CH")

    return args


def _build_scoring_function(atom_type: str) -> Callable[[np.ndarray, np.ndarray], float]:
    def _scorer(spec: np.ndarray, shifts: np.ndarray) -> float:
        return local_evidence_score(
            spec,
            shifts,
            atom_type=atom_type,
        )

    return _scorer


def main() -> int:
    args = parse_args()

    if args.atom_type in {"C", "H"}:
        reranked_df = rerank(
            shift_csv=args.shift_csv,
            prediction_smiles_path=args.prediction_smiles_path,
            spectra_files_path=args.spectra_files_path,
            test_index_path=args.test_index_path,
            scoring_function=_build_scoring_function(atom_type=args.atom_type),
            atom_type=args.atom_type,
            scoring_order=args.scoring_order,
        )
    else:
        reranked_df = rerank_ch(
            shift_csv_c=args.shift_csv_c,
            shift_csv_h=args.shift_csv_h,
            prediction_smiles_path=args.prediction_smiles_path,
            spectra_files_path=args.spectra_files_path,
            test_index_path=args.test_index_path,
        )

    metrics = evaluate_rerank_accuracy(reranked_df, top_k=args.top_k)
    print(metrics)

    if args.save_path is not None:
        args.save_path.parent.mkdir(parents=True, exist_ok=True)
        reranked_df.to_csv(args.save_path, index=False)
        print(f"Saved reranked predictions to: {args.save_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
