"""
Build an HMDB HSQC dataset from HMDB XML peak files plus an HMDB structures SDF.

- Assumed input layout: (can be downloaded from HMDB website)
    * an XML directory containing HMDB 2D NMR XML files
    * an SDF file containing HMDB structures with HMDB accession IDs
- Assumed XML content:
    * only HSQC spectra are kept
    * only spectra with a 1H/13C nucleus pair are kept
    * peak lists are read from `nmr-two-d-peaks`
- Processing:
    * parse XML files recursively in sorted order
    * extract HMDB accession, solvent, and HSQC peak list
    * resolve each HMDB accession to a no-stereo canonical SMILES from the SDF
    * optionally filter molecules by heavy-atom count or SMILES length
    * deduplicate by `no_stereo_smiles`, keeping the first occurrence in deterministic XML order
    * rasterize each HSQC peak list onto the fixed 512x512 model grid
    * optionally apply Gaussian broadening and intensity normalization
    * write HSQC matrices to `spectra.h5`
    * write sample metadata to `full_index.parquet`
    * additionally write a `full_index_cdcl3.parquet` subset filtered to solvent `CDCl3`
- Outputs:
    * `spectra.h5` with dataset:
        - `hsqc`: (N, 512, 512) float32
    * `full_index.parquet`
    * `full_index_cdcl3.parquet`

Example:
  python src/build_hmdb_hsqc_dataset.py \
    --xml_dir /YOUR_PATH_TO/HMDB_xml/2d \
    --sdf_path /YOUR_PATH_TO/structures.sdf \
    --output_dir /YOUR_OUTPUT_DIR \
    --normalize
"""

from __future__ import annotations

import argparse
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from tqdm.auto import tqdm


# HSQC fixed grid definition (descending ppm axes)
H_PPM_START = 10.0
H_PPM_END = -2.0
H_DIM = 512

C_PPM_START = 230.0
C_PPM_END = -20.0
C_DIM = 512


def _text_or_none(elem: ET.Element, tag: str) -> Optional[str]:
    child = elem.find(tag)
    if child is None or child.text is None:
        return None
    text = child.text.strip()
    return text if text else None


def _float_or_none(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_hsqc_xml_info(xml_path: Path) -> Optional[Dict[str, Any]]:
    """
    Extract HMDB HSQC fields from one XML file.

    Returns dict with:
      - database_id: str
      - solvent: Optional[str]
      - peaks: List[Tuple[h_ppm, c_ppm, intensity]]
      - source_file: str

    Rules:
      - Accept only nucleus pairs {1H, 13C}.
      - If nucleus-x=13C and nucleus-y=1H, swap x/y per peak.
      - Otherwise skip file.
    """
    xml_path = Path(xml_path)

    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return None

    database_id = _text_or_none(root, "database-id")
    if not database_id:
        return None

    solvent = _text_or_none(root, "solvent")
    notes = _text_or_none(root, "notes")
    nucleus_x = _text_or_none(root, "nucleus-x")
    nucleus_y = _text_or_none(root, "nucleus-y")

    if notes != "HSQC":
        return None

    if nucleus_x is None or nucleus_y is None:
        return None

    pair = (nucleus_x.strip(), nucleus_y.strip())
    if pair == ("1H", "13C"):
        swap_axes = False
    elif pair == ("13C", "1H"):
        swap_axes = True
    else:
        return None

    peaks: List[Tuple[float, float, float]] = []
    for peak_elem in root.findall("./nmr-two-d-peaks/nmr-two-d-peak"):
        x_ppm = _float_or_none(_text_or_none(peak_elem, "chemical-shift-x"))
        y_ppm = _float_or_none(_text_or_none(peak_elem, "chemical-shift-y"))
        intensity = _float_or_none(_text_or_none(peak_elem, "intensity"))

        if x_ppm is None or y_ppm is None or intensity is None:
            continue

        if swap_axes:
            h_ppm, c_ppm = y_ppm, x_ppm
        else:
            h_ppm, c_ppm = x_ppm, y_ppm

        peaks.append((h_ppm, c_ppm, intensity))

    if not peaks:
        return None

    return {
        "database_id": database_id,
        "solvent": solvent,
        "peaks": peaks,
        "source_file": xml_path.name,
    }


def peaks_to_hsqc_matrix(
    peaks: List[Tuple[float, float, float]],
    *,
    h_start: float = H_PPM_START,
    h_end: float = H_PPM_END,
    h_dim: int = H_DIM,
    c_start: float = C_PPM_START,
    c_end: float = C_PPM_END,
    c_dim: int = C_DIM,
    normalize: bool = False,
    gaussian_broadening: bool = False,
    h_sigma_bins: float = 1.0,
    c_sigma_bins: float = 1.0,
) -> np.ndarray:
    """
    Convert HSQC peak list into 512x512 matrix for model input.

    Axis convention:
      - Columns: 1H axis (10 -> -2 ppm)
      - Rows:    13C axis (230 -> -20 ppm)

    Options:
      - normalize=True: scale max intensity to 1.0.
      - gaussian_broadening=True: spread each peak with a separable Gaussian in bin space.
        Set either sigma to 0 to disable broadening on that axis.

    Without broadening, peak collisions keep max intensity.
    """
    mat = np.zeros((c_dim, h_dim), dtype=np.float32)

    # Use exact end-points with fixed size; implied steps are close to requested
    # (~0.023 ppm for 1H and ~0.488 ppm for 13C).
    h_step = (h_start - h_end) / (h_dim - 1)
    c_step = (c_start - c_end) / (c_dim - 1)

    for h_ppm, c_ppm, intensity in peaks:
        h_idx = int(np.round((h_start - h_ppm) / h_step))
        c_idx = int(np.round((c_start - c_ppm) / c_step))

        if not (0 <= h_idx < h_dim and 0 <= c_idx < c_dim):
            continue

        inten = float(intensity)
        if gaussian_broadening and (h_sigma_bins > 0.0 or c_sigma_bins > 0.0):
            if h_sigma_bins > 0.0:
                h_radius = int(np.ceil(3.0 * h_sigma_bins))
                h_lo = max(0, h_idx - h_radius)
                h_hi = min(h_dim - 1, h_idx + h_radius)
                h_offsets = np.arange(h_lo, h_hi + 1, dtype=np.float32) - float(h_idx)
                h_w = np.exp(-0.5 * (h_offsets / float(h_sigma_bins)) ** 2)
            else:
                h_lo = h_idx
                h_hi = h_idx
                h_w = np.array([1.0], dtype=np.float32)

            if c_sigma_bins > 0.0:
                c_radius = int(np.ceil(3.0 * c_sigma_bins))
                c_lo = max(0, c_idx - c_radius)
                c_hi = min(c_dim - 1, c_idx + c_radius)
                c_offsets = np.arange(c_lo, c_hi + 1, dtype=np.float32) - float(c_idx)
                c_w = np.exp(-0.5 * (c_offsets / float(c_sigma_bins)) ** 2)
            else:
                c_lo = c_idx
                c_hi = c_idx
                c_w = np.array([1.0], dtype=np.float32)

            kernel = np.outer(c_w, h_w).astype(np.float32)
            mat[c_lo:c_hi + 1, h_lo:h_hi + 1] += np.float32(inten) * kernel
        else:
            if inten > mat[c_idx, h_idx]:
                mat[c_idx, h_idx] = np.float32(inten)

    if normalize:
        vmax = float(mat.max())
        if vmax > 0.0:
            mat /= np.float32(vmax)

    return mat


def _normalize_hmdb_id(raw: str) -> Optional[str]:
    if not raw:
        return None

    text = raw.strip().upper()
    m = re.search(r"HMDB\d{5,7}", text)
    if m:
        token = m.group(0)
        digits = token.replace("HMDB", "")
        return f"HMDB{int(digits):07d}"

    m_num = re.fullmatch(r"\d{1,7}", text)
    if m_num:
        return f"HMDB{int(text):07d}"

    return None


def smiles_to_formula(smi: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return rdMolDescriptors.CalcMolFormula(mol)


def smiles_heavy_atom_count(smi: str) -> Optional[int]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return int(mol.GetNumHeavyAtoms())


def build_hmdb_to_no_stereo_smiles_map(sdf_path: Path) -> Dict[str, str]:
    """
    Build lookup: HMDB_ID -> no-stereo canonical SMILES from an SDF file.

    The parser tries common property keys and also falls back to `_Name` if it
    contains an HMDB accession.
    """
    sdf_path = Path(sdf_path)
    suppl = Chem.SDMolSupplier(str(sdf_path), sanitize=True, removeHs=False)

    id_key = "DATABASE_ID"

    hmdb_to_smiles: Dict[str, str] = {}

    for mol in tqdm(suppl, desc="Indexing SDF", leave=False):
        if mol is None:
            continue

        hmdb_id: Optional[str] = None
        if mol.HasProp(id_key):
            hmdb_id = _normalize_hmdb_id(mol.GetProp(id_key))
        if hmdb_id is None:
            continue

        mol_no_h = Chem.RemoveHs(mol)
        no_stereo = Chem.MolToSmiles(mol_no_h, isomericSmiles=False, canonical=True)
        if not no_stereo:
            continue

        # Keep first occurrence deterministically in SDF order.
        if hmdb_id not in hmdb_to_smiles:
            hmdb_to_smiles[hmdb_id] = no_stereo

    return hmdb_to_smiles


def hmdb_id_to_no_stereo_smiles(hmdb_id: str, hmdb_lookup: Dict[str, str]) -> Optional[str]:
    """Resolve HMDB id to no-stereo canonical SMILES via a prebuilt lookup."""
    norm = _normalize_hmdb_id(hmdb_id)
    if norm is None:
        return None
    return hmdb_lookup.get(norm)


def process_hmdb_hsqc_dataset(
    xml_dir: Path,
    sdf_path: Path,
    output_dir: Path,
    *,
    normalize: bool = False,
    gaussian_broadening: bool = False,
    h_sigma_bins: float = 1.0,
    c_sigma_bins: float = 1.0,
    max_heavy_atoms_exclusive: Optional[int] = None,
    max_smiles_length: Optional[int] = None,
) -> pd.DataFrame:
    """
    Process all XML files and build:
      - spectra.h5 with dataset `hsqc` of shape (N, 512, 512)
      - full_index.parquet with sample metadata
    """
    xml_dir = Path(xml_dir)
    sdf_path = Path(sdf_path)
    output_dir = Path(output_dir)

    xml_files = sorted(xml_dir.rglob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML files found under: {xml_dir}")
    if not sdf_path.exists():
        raise FileNotFoundError(f"SDF file not found: {sdf_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    h5_path = output_dir / "spectra.h5"
    index_path = output_dir / "full_index.parquet"
    index_cdcl3_path = output_dir / "full_index_cdcl3.parquet"

    hmdb_lookup = build_hmdb_to_no_stereo_smiles_map(sdf_path)

    total_xml = 0
    parsed_xml = 0
    skipped_no_parse = 0
    skipped_no_sdf_match = 0
    skipped_duplicates = 0
    skipped_heavy_atom_filter = 0
    skipped_smiles_length_filter = 0
    written = 0

    index_rows: List[Dict[str, Any]] = []
    seen_no_stereo: set[str] = set()

    with h5py.File(h5_path, "w") as h5f:
        ds_hsqc = h5f.create_dataset(
            "hsqc",
            shape=(0, C_DIM, H_DIM),
            maxshape=(None, C_DIM, H_DIM),
            dtype="float32",
            chunks=(1, C_DIM, H_DIM),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )

        for xml_file in tqdm(xml_files, desc="Processing XML"):
            total_xml += 1
            info = extract_hsqc_xml_info(xml_file)
            if info is None:
                skipped_no_parse += 1
                continue
            parsed_xml += 1

            no_stereo = hmdb_id_to_no_stereo_smiles(info["database_id"], hmdb_lookup)
            if no_stereo is None:
                skipped_no_sdf_match += 1
                continue

            if max_heavy_atoms_exclusive is not None:
                heavy_atoms = smiles_heavy_atom_count(no_stereo)
                if heavy_atoms is not None and heavy_atoms >= max_heavy_atoms_exclusive:
                    skipped_heavy_atom_filter += 1
                    continue

            if max_smiles_length is not None and len(no_stereo) > max_smiles_length:
                skipped_smiles_length_filter += 1
                continue

            # Dedup by no_stereo_smiles: keep first occurrence in deterministic XML order.
            if no_stereo in seen_no_stereo:
                skipped_duplicates += 1
                continue

            hsqc = peaks_to_hsqc_matrix(
                info["peaks"],
                normalize=normalize,
                gaussian_broadening=gaussian_broadening,
                h_sigma_bins=h_sigma_bins,
                c_sigma_bins=c_sigma_bins,
            )

            idx = ds_hsqc.shape[0]
            ds_hsqc.resize(idx + 1, axis=0)
            ds_hsqc[idx, :, :] = hsqc
            written += 1
            seen_no_stereo.add(no_stereo)

            index_rows.append(
                {
                    "h5_index": idx,
                    "database_id": _normalize_hmdb_id(info["database_id"]),
                    "no_stereo_smiles": no_stereo,
                    "formula": smiles_to_formula(no_stereo),
                    "solvent": info["solvent"],
                    "num_peaks": len(info["peaks"]),
                    "source_file": info["source_file"],
                }
            )

    index_df = pd.DataFrame(index_rows)
    index_df.to_parquet(index_path, index=False)
    filter_parquet_to_cdcl3(str(index_path), str(index_cdcl3_path))

    print("=== HMDB HSQC build report ===")
    print(f"XML files discovered: {len(xml_files)}")
    print(f"XML parsed successfully: {parsed_xml}")
    print(f"Skipped (invalid/missing HSQC fields): {skipped_no_parse}")
    print(f"Skipped (no HMDB id match in SDF): {skipped_no_sdf_match}")
    print(
        "Skipped (heavy atom filter): "
        f"{skipped_heavy_atom_filter}"
        + (
            f" [heavy atoms >= {max_heavy_atoms_exclusive}]"
            if max_heavy_atoms_exclusive is not None
            else " [disabled]"
        )
    )
    print(
        "Skipped (SMILES length filter): "
        f"{skipped_smiles_length_filter}"
        + (
            f" [length > {max_smiles_length}]"
            if max_smiles_length is not None
            else " [disabled]"
        )
    )
    print(f"Skipped (duplicate no_stereo_smiles): {skipped_duplicates}")
    print(f"Samples written: {written}")
    print(f"Intensity normalization: {normalize}")
    print(f"Gaussian broadening: {gaussian_broadening}")
    if gaussian_broadening:
        print(f"Gaussian sigma (H bins): {h_sigma_bins}")
        print(f"Gaussian sigma (C bins): {c_sigma_bins}")
    print(f"HDF5 saved to: {h5_path}")
    print(f"Index saved to: {index_path}")
    print(f"CDCl3 index saved to: {index_cdcl3_path}")

    return index_df


def filter_parquet_to_cdcl3(input_parquet: str, output_parquet: str) -> pd.DataFrame:
    """
    Read a parquet dataset, keep only rows with solvent == CDCl3, and write a new parquet.

    Matching is case-insensitive and ignores surrounding whitespace.
    Returns the filtered DataFrame.
    """
    in_path = Path(input_parquet)
    out_path = Path(output_parquet)

    df = pd.read_parquet(in_path)

    solvent = df["solvent"].astype(str).str.strip().str.lower()
    filtered = df.loc[solvent == "cdcl3"].reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_parquet(out_path, index=False)

    print(f"Input rows: {len(df)}")
    print(f"CDCl3 rows: {len(filtered)}")
    print(f"Saved: {out_path}")

    return filtered


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build HMDB HSQC dataset from XML spectra + SDF structures."
    )
    parser.add_argument("--xml_dir", type=Path, required=True, help="Directory containing HMDB HSQC XML files")
    parser.add_argument("--sdf_path", type=Path, required=True, help="SDF file containing molecules with HMDB IDs")
    parser.add_argument("--output_dir", type=Path, required=True, help="Output directory for spectra.h5 and full_index.parquet")
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize each HSQC matrix intensity to [0, 1].",
    )
    parser.add_argument(
        "--gaussian_broadening",
        action="store_true",
        help="Apply 2D Gaussian broadening to HSQC peaks before optional normalization.",
    )
    parser.add_argument(
        "--h_sigma_bins",
        type=float,
        default=1.0,
        help="Gaussian sigma along 1H axis in bin units (used with --gaussian_broadening; set 0 to disable H broadening).",
    )
    parser.add_argument(
        "--c_sigma_bins",
        type=float,
        default=1.0,
        help="Gaussian sigma along 13C axis in bin units (used with --gaussian_broadening; set 0 to disable C broadening).",
    )
    parser.add_argument(
        "--max_heavy_atoms_exclusive",
        type=int,
        default=None,
        help="If set, skip molecules whose no-stereo SMILES heavy-atom count is >= this value.",
    )
    parser.add_argument(
        "--max_smiles_length",
        type=int,
        default=None,
        help="If set, skip molecules whose no-stereo SMILES length is > this value.",
    )
    args = parser.parse_args()

    t0 = time.time()
    process_hmdb_hsqc_dataset(
        xml_dir=args.xml_dir,
        sdf_path=args.sdf_path,
        output_dir=args.output_dir,
        normalize=args.normalize,
        gaussian_broadening=args.gaussian_broadening,
        h_sigma_bins=args.h_sigma_bins,
        c_sigma_bins=args.c_sigma_bins,
        max_heavy_atoms_exclusive=args.max_heavy_atoms_exclusive,
        max_smiles_length=args.max_smiles_length,
    )
    t1 = time.time()
    print(f"Total processing time: {(t1 - t0) / 60:.2f} minutes")


if __name__ == "__main__":
    main()
