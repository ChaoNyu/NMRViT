# NMRViT

## Introduction

This is the official implementation of the NMRViT model from ["End-to-end Molecular Structure Elucidation from Multimodal NMR Spectra Images using Vision Transformers"](https://pubs.rsc.org/sc/article/17/26/13072/1224026/End-to-end-molecular-structure-elucidation-from).

![NMRViT table of contents figure](fig/NMRViT-toc.png)

## Environment Setup

```bash
conda create -n nmrvit python=3.12.9 -y
conda activate nmrvit

pip install \
  torch==2.6.0 torchvision==0.21.0 \
  pytorch-lightning==2.5.1 lightning==2.5.1 \
  transformers==4.50.3 hydra-core==1.3.2 omegaconf==2.3.0 wandb==0.19.8 \
  numpy==2.2.4 pandas==2.2.3 scipy==1.15.2 scikit-learn==1.6.1 \
  h5py==3.14.0 pyarrow==19.0.1 fastparquet==2024.11.0 \
  regex==2024.11.6 tqdm==4.67.1 pyyaml==6.0.2 \
  rdkit==2024.9.6 torch-geometric==2.6.1
```

If you use a different CUDA setup, you may need to install a matching PyTorch build first and then install the remaining packages afterward.

## Data Preparation

We provide the processed Chemical Education dataset and the processed HMDB-HSQC dataset in this repository:

- `datasets/chem_edu_ch/`
- `datasets/hmdb_hsqc/`

The detailed data-processing scripts are in `src/utils/`:

- `src/utils/build_chem_edu_dataset.py`
- `src/utils/build_hmdb_hsqc_dataset.py`
- `src/utils/build_multimodal_dataset.py`

`build_chem_edu_dataset.py` can also be used to prepare a user-customized dataset from MNova files. The expected workflow is:

1. Export 1H and 13C spectra from MNova as CSV files.
2. Put the exported 1H CSV files in one directory and the exported 13C CSV files in another directory.
3. Make sure matching 1H and 13C files have the same filename stem.
4. Prepare a compounds CSV file that maps each filename stem to a SMILES string.

We provide MNova batch-export scripts for this step:

- `datasets/export_1H_full.qs`
- `datasets/export_13C_full.qs`

These scripts batch-process `.mnova` files, apply automatic phase correction and baseline correction, and export CSV files with two columns: `ppm` and `intensity`.

After exporting the CSV files, you can build a custom dataset with:

```bash
python src/utils/build_chem_edu_dataset.py \
  --input-dir-c /path/to/13C_csv \
  --input-dir-h /path/to/1H_csv \
  --compounds-csv-path /path/to/compounds.csv \
  --output-dir /path/to/output_dataset \
  --name-col "Compound/Filename" \
  --smiles-col "SMILES" \
  --remove-ref-peak \
  --remove-solvent-peak-c
```

The compounds CSV should contain one column for the molecule/file name and one column for the SMILES string. The file names are matched to the CSV by lower-cased filename stem.

## Run Prediction

The trained model checkpoints and their matching Hydra config files are available from Zenodo:

- Zenodo: https://zenodo.org/records/21423825

Each checkpoint should be used together with the `config.yaml` file for the same model. `src/test.py` expects a Hydra run-style directory containing `.hydra/config.yaml` and `checkpoints/best.ckpt`. For example, to prepare the HSQC model:

```bash
mkdir -p /path/to/NMRViT-HSQC/.hydra /path/to/NMRViT-HSQC/checkpoints
cp /path/to/hydra_config/NMRViT-HSQC/config.yaml /path/to/NMRViT-HSQC/.hydra/config.yaml
cp /path/to/NMRViT-HSQC.ckpt /path/to/NMRViT-HSQC/checkpoints/best.ckpt
```

Use the matching config folder for each downloaded checkpoint:

- `NMRViT-H.ckpt` with `hydra_config/NMRViT-H/config.yaml`
- `NMRViT-C.ckpt` with `hydra_config/NMRViT-C/config.yaml`
- `NMRViT-CH.ckpt` with `hydra_config/NMRViT-CH/config.yaml`
- `NMRViT-HSQC.ckpt` with `hydra_config/NMRViT-HSQC/config.yaml`
- `NMRViT-CHHSQC.ckpt` with `hydra_config/NMRViT-CHHSQC/config.yaml`

To run prediction on a dataset and generate `predictions.txt`, use commands like:

```bash
python src/test.py \
  --resume_dir /path/to/NMRViT-HSQC \
  --save_predictions \
  data.h5_path=/path/to/dataset/spectra.h5 \
  data.test_index=/path/to/dataset/test_index.parquet \
  data.num_workers=10 \
  logging.log_dir=/path/to/test_outputs
```

The model architecture and default modality are loaded from the saved Hydra config, so use the config file that matches the checkpoint. The generated predictions are optionally written to `predictions.txt` in the test log directory.

## Rerank Predictions with CSTShift

Reranking uses the model predictions in `predictions.txt`, prepares CSTShift inputs, runs CSTShift to predict atomic chemical shifts, and then reranks the candidate molecules with `src/rerank.py`.

An example CSTShift test config is provided as:

- `src/cstshift_rerank.yaml`

### Single-atom Reranking (`C` or `H`)

1. Prepare CSTShift input from model predictions:

```bash
python src/prepare_cstshift_input.py \
  --prediction_path /path/to/predictions.txt \
  --out_dir /path/to/cstshift_inputC \
  --atom_type C \
  --formula_filter true
```

For HSQC-driven reranking, you can additionally use `--hsqc_direct_bond_only`.

2. Run CSTShift in the CSTShift repository with your test config. Check https://github.com/ChaoNyu/CSTShift for more details.

3. Rerank the predictions:

```bash
python src/rerank.py \
  --shift-csv /path/to/loss_test.csv \
  --spectra-files-path /path/to/dataset_dir \
  --test-index-path /path/to/test_index.parquet \
  --prediction-smiles-path /path/to/cstshift_inputC/raw/smiles.csv \
  --atom-type C \
  --top-k 5 \
  --save-path /path/to/reranked_predictions.csv
```

### HSQC Reranking

Prepare CSTShift inputs separately for `C` and `H`, run CSTShift twice, and then rerank with:

```bash
python src/rerank.py \
  --atom-type CH \
  --shift-csv-c /path/to/C/loss_test.csv \
  --shift-csv-h /path/to/H/loss_test.csv \
  --spectra-files-path /path/to/dataset_dir \
  --test-index-path /path/to/test_index.parquet \
  --prediction-smiles-path /path/to/cstshift_inputC/raw/smiles.csv \
  --top-k 5 \
  --save-path /path/to/reranked_CH.csv
```

## Train a New Model

```bash
python src/run.py \
  trainer.epochs=200 \
  data.num_workers=10 \
  data.h5_path=/path/to/dataset/spectra.h5 \
  data.train_index=/path/to/dataset/train_index.parquet \
  data.val_index=/path/to/dataset/val_index.parquet \
  data.modalities=[spec_h] \
  model=h \
  model.encoders.spec_h.patch_size=50 \
  model.encoders.spec_h.patch_dropout_prob=0.5
```
