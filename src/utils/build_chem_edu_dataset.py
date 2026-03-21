"""
Build a ChemEdu C+H NMR dataset from exported CSV spectra plus a compound-to-SMILES table.

- Processing before this script:
    * MNova files are available from Chem Edu paper
    * Export 13C and 1H spectra as CSV files with the script of export_1H_full.qs and export_13C_full.qs
- Assumed input layout:
    * one directory of 13C CSV files
    * one directory of 1H CSV files
    * one compounds CSV mapping file stem -> SMILES
  The two spectrum directories should contain matching filenames for molecules that have both
  spectra. Filenames are matched by lower-cased stem.
- Assumed CSV format:
    * each spectrum CSV contains `ppm` and `intensity` columns
    * the compounds CSV contains a name column and a SMILES column
- Processing:
    * load matching 13C/1H CSV pairs only
    * map each filename to a SMILES string
    * canonicalize to non-isomeric SMILES for deduplication
    * convert each spectrum onto the fixed 10,000-point grid used by the model
    * optionally remove the reference peak and the 13C solvent peak
    * keep only the first occurrence of each `no_stereo_smiles`
    * write aligned `spec_c` and `spec_h` arrays to `spectra.h5`
    * write a parquet index mapping `h5_index` to molecule metadata
- Outputs:
    * `spectra.h5` with datasets:
        - `spec_c`: (N, 10000) float32
        - `spec_h`: (N, 10000) float32
    * `full_index.parquet` with columns:
        - `h5_index`, `SMILES`, `canonical_smiles`, `no_stereo_smiles`, `formula`

Example:
  python src/build_chem_edu_dataset.py \
    --input-dir-c /YOUR_PATH_TO/13C_csv \
    --input-dir-h /YOUR_PATH_TO/1H_csv \
    --compounds-csv-path /YOUR_PATH_TO/compounds.csv \
    --output-dir /YOUR_OUTPUT_DIR \
    --name-col name \
    --smiles-col smiles \
    --remove-ref-peak \
    --remove-solvent-peak-c
"""

from pathlib import Path
from typing import Optional, List, Dict
import argparse
import pandas as pd
import numpy as np
import h5py
from tqdm.auto import tqdm
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


def get_canonical_smiles(smi: str, remove_stereo: bool = False) -> Optional[str]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(
        mol,
        isomericSmiles=not remove_stereo,
        canonical=True,
    )


def smiles_to_formula(smi: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return rdMolDescriptors.CalcMolFormula(mol)


def spectrum_to_fixed_grid_norm(
    positions: np.ndarray,
    intensities: np.ndarray,
    atom_type: str = "C",
):
    """
    Map a 1D spectrum already at target resolution onto a fixed grid,
    then clip negatives and normalize to [0, 1].

    - Target grid for C: 230 -> -20 ppm (descending), step 0.025 ppm.
    - Target grid for H: 10 -> -2 ppm (descending), step 0.0012 ppm.
    - Output length: 10,000 points.
    - Out-of-range points discarded; missing bins filled with 0.
    - Negative values clipped to 0; then normalize by max.
    """
    params = {
        "C": (230.0, -20.0, 0.025),
        "H": (10.0, -2.0, 0.0012),
    }
    ppm_start, ppm_end, step = params[atom_type]

    n_points = int(round((ppm_start - ppm_end) / step))
    assert n_points == 10000, n_points

    target_positions = ppm_start - np.arange(n_points, dtype=np.float32) * step

    idx = np.round((ppm_start - positions) / step).astype(np.int64)
    mask = (idx >= 0) & (idx < n_points)

    target_intensities = np.zeros(n_points, dtype=np.float32)
    target_intensities[idx[mask]] = intensities[mask].astype(np.float32)

    if np.any(target_intensities < 0):
        min_val = float(target_intensities.min())
        print(f"[Warning] Negative intensities detected. Min = {min_val}")
        target_intensities[target_intensities < 0] = 0.0

    vmax = float(target_intensities.max())
    if vmax > 0:
        target_intensities_norm = target_intensities / vmax
    else:
        target_intensities_norm = np.zeros_like(target_intensities, dtype=np.float32)

    return target_positions, target_intensities_norm


def _load_spectrum_from_csv(
    csv_path: Path,
    atom_type: str,
    remove_ref_peak: bool,
    remove_solvent_peak: bool,
) -> Optional[np.ndarray]:
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"[WARN] Failed to read {csv_path}: {e}")
        return None

    ori_intensities = df["intensity"].to_numpy(dtype=np.float32).ravel()
    ori_positions = df["ppm"].to_numpy(dtype=np.float32).ravel()
    positions, intensities = spectrum_to_fixed_grid_norm(
        ori_positions,
        ori_intensities,
        atom_type=atom_type,
    )

    if np.any(intensities < 0):
        print("Negative intensity detected. Min value:", intensities.min())
        intensities[intensities < 0] = 0.0

    if remove_ref_peak and np.any((positions >= -0.1) & (positions <= 0.1)):
        mask_center = (positions >= -0.1) & (positions <= 0.1)
        intensities[mask_center] = 0.0

    if remove_solvent_peak and atom_type == "C":
        mask_center_solvent = ((positions >= 76.0) & (positions <= 78.5)) | (
            (positions >= 38.5) & (positions <= 40.5)
        )
        intensities[mask_center_solvent] = 0.0

    return intensities


def process_csv_dirs_merged(
    input_dir_c: Path,
    input_dir_h: Path,
    h5_path: Path,
    index_path: Path,
    compounds_csv_path: Path,
    name_col: str = "Compound/Filename",
    smiles_col: str = "SMILES",
    csv_glob: str = "*.csv",
    remove_ref_peak: bool = False,
    remove_solvent_peak_c: bool = False,
) -> pd.DataFrame:
    """
    Build an aligned C+H dataset from two CSV directories.

    Only molecules present in both directories are kept. Duplicate molecules are removed using
    `no_stereo_smiles`, keeping the first matched filename in sorted traversal order.
    """
    compound_names = pd.read_csv(Path(compounds_csv_path).expanduser())
    input_dir_c = input_dir_c.expanduser()
    input_dir_h = input_dir_h.expanduser()

    csv_files_c = sorted(input_dir_c.glob(csv_glob))
    csv_files_h = sorted(input_dir_h.glob(csv_glob))
    if not csv_files_c:
        raise FileNotFoundError(f"No CSV files found in {input_dir_c} with glob '{csv_glob}'")
    if not csv_files_h:
        raise FileNotFoundError(f"No CSV files found in {input_dir_h} with glob '{csv_glob}'")

    names_c = {p.stem.lower(): p for p in csv_files_c}
    names_h = {p.stem.lower(): p for p in csv_files_h}

    only_c = sorted(set(names_c) - set(names_h))
    only_h = sorted(set(names_h) - set(names_c))
    both = sorted(set(names_c) & set(names_h))

    if only_c:
        print(f"[INFO] C-only molecules (missing H): {len(only_c)}")
        for name in only_c:
            print(f"[SKIP] Missing H CSV for: {name}")
    if only_h:
        print(f"[INFO] H-only molecules (missing C): {len(only_h)}")
        for name in only_h:
            print(f"[SKIP] Missing C CSV for: {name}")

    rows: List[Dict] = []
    skipped_name2smiles = 0
    skipped_smiles_canon = 0
    skipped_duplicates = 0
    skipped_read = 0
    processed = 0
    seen_smiles: set[str] = set()

    with h5py.File(h5_path, "w") as h5f:
        ds_c = None
        ds_h = None

        for mol_name in tqdm(both, desc="Processing merged C/H CSV files"):
            matched = compound_names[compound_names[name_col] == mol_name]
            if matched.empty:
                print(
                    f"[WARN] Molecule name '{mol_name}' not found in compounds CSV "
                    f"(column '{name_col}'), skipping."
                )
                skipped_name2smiles += 1
                continue
            smiles = matched.iloc[0][smiles_col]

            no_stereo = get_canonical_smiles(smiles, remove_stereo=True)
            if not no_stereo:
                print(
                    f"[WARN] Could not canonicalize SMILES for '{mol_name}' "
                    f"(SMILES={smiles}), skipping."
                )
                skipped_smiles_canon += 1
                continue

            if no_stereo in seen_smiles:
                print(f"[SKIP] Duplicate molecule (no_stereo_smiles) for: {mol_name}")
                skipped_duplicates += 1
                continue

            canonical_smiles = get_canonical_smiles(smiles, remove_stereo=False)
            if not canonical_smiles:
                print(
                    f"[WARN] Could not canonicalize stereo-preserving SMILES for '{mol_name}', "
                    "skipping."
                )
                skipped_smiles_canon += 1
                continue

            c_path = names_c[mol_name]
            h_path = names_h[mol_name]

            intensities_c = _load_spectrum_from_csv(
                csv_path=c_path,
                atom_type="C",
                remove_ref_peak=remove_ref_peak,
                remove_solvent_peak=remove_solvent_peak_c,
            )
            intensities_h = _load_spectrum_from_csv(
                csv_path=h_path,
                atom_type="H",
                remove_ref_peak=remove_ref_peak,
                remove_solvent_peak=False,
            )

            if intensities_c is None or intensities_h is None:
                print(f"[WARN] Failed to read spectra for '{mol_name}', skipping.")
                skipped_read += 1
                continue

            formula = smiles_to_formula(no_stereo)

            if ds_c is None or ds_h is None:
                ds_c = h5f.create_dataset(
                    "spec_c",
                    shape=(0, 10000),
                    maxshape=(None, 10000),
                    dtype="float32",
                    chunks=(1, 10000),
                    compression="gzip",
                    compression_opts=4,
                )
                ds_h = h5f.create_dataset(
                    "spec_h",
                    shape=(0, 10000),
                    maxshape=(None, 10000),
                    dtype="float32",
                    chunks=(1, 10000),
                    compression="gzip",
                    compression_opts=4,
                )

            idx = ds_c.shape[0]
            ds_c.resize(idx + 1, axis=0)
            ds_h.resize(idx + 1, axis=0)
            ds_c[idx, :] = intensities_c
            ds_h[idx, :] = intensities_h

            rows.append(
                {
                    "h5_index": idx,
                    "SMILES": smiles,
                    "canonical_smiles": canonical_smiles,
                    "no_stereo_smiles": no_stereo,
                    "formula": formula,
                }
            )
            seen_smiles.add(no_stereo)
            processed += 1

    index_df = pd.DataFrame(rows)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_df.to_parquet(index_path, index=False)

    print(f"Total C files        : {len(csv_files_c)}")
    print(f"Total H files        : {len(csv_files_h)}")
    print(f"Matched C/H pairs    : {len(both)}")
    print(f"Processed pairs      : {processed}")
    print(f"Skipped (name->SMILES failed)  : {skipped_name2smiles}")
    print(f"Skipped (SMILES canonicalization failed): {skipped_smiles_canon}")
    print(f"Skipped (duplicate molecules)  : {skipped_duplicates}")
    print(f"Skipped (read errors)          : {skipped_read}")
    print(f"Index saved to: {index_path}")
    print(f"HDF5 saved to:  {h5_path}")

    return index_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a ChemEdu C+H dataset from separate 13C and 1H CSV exports."
    )
    parser.add_argument("--input-dir-c", type=Path, required=True)
    parser.add_argument("--input-dir-h", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--compounds-csv-path", type=Path, required=True)
    parser.add_argument("--name-col", type=str, default="Compound/Filename")
    parser.add_argument("--smiles-col", type=str, default="SMILES")
    parser.add_argument("--csv-glob", type=str, default="*.csv")
    parser.add_argument("--h5-filename", type=str, default="spectra.h5")
    parser.add_argument("--index-filename", type=str, default="full_index.parquet")
    parser.add_argument("--remove-ref-peak", action="store_true")
    parser.add_argument("--remove-solvent-peak-c", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    h5_path = output_dir / args.h5_filename
    index_path = output_dir / args.index_filename

    process_csv_dirs_merged(
        input_dir_c=args.input_dir_c,
        input_dir_h=args.input_dir_h,
        h5_path=h5_path,
        index_path=index_path,
        compounds_csv_path=args.compounds_csv_path,
        name_col=args.name_col,
        smiles_col=args.smiles_col,
        csv_glob=args.csv_glob,
        remove_ref_peak=args.remove_ref_peak,
        remove_solvent_peak_c=args.remove_solvent_peak_c,
    )
    print("Done.")
    print(f"HDF5 file : {h5_path}")
    print(f"Index file: {index_path}")


if __name__ == "__main__":
    main()
