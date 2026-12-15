# SSEL: Hierarchical Embedding of DNA Barcode Taxonomy

[Project page](https://bioscan-ml.org/ssel/) · [DNA-only demo](https://bioscan-ml.org/ssel/demo/) · [Model weights](https://huggingface.co/bioscan-ml/ssel)

This repository provides **DNA inference and evaluation** for our UniReps 2026 poster, *Hierarchical Embedding of DNA Barcode Taxonomy with Hyperbolic Entailment Cones*, plus an additional 40-epoch DNA-only SSEL checkpoint.

SSEL represents DNA barcodes and taxonomic labels in a shared hyperbolic space. Given a barcode, the released model predicts Order, Family, Genus and Species, checks which label cones contain its embedding, and flags a potentially unseen species when the embedding falls outside every training-known Species cone.

The interactive demo shows a separate 2D model trained on five orders. The released checkpoints below use 768 dimensions.

## Released models

| Method | Training epochs | Checkpoint (`last.pth`) | Test embeddings | Inference settings |
| --- | ---: | --- | --- | --- |
| SSEL (UniReps) | 15 | [`ssel`](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/ckpt/bioscan_clip/bioscan_5m/SEL_structure_v2_768d_dna_nonres_margin05_gap05_weight10_15epochs_seed42/last.pth?download=true) | [DNA](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/extracted_embedding/bioscan_5m/SEL_structure_v2_768d_dna_nonres_margin05_gap05_weight10_15epochs_seed42/extracted_feature_from_test_split.hdf5?download=true) | [Config](ssel/assets/model_configs.json) |
| SSEL | 40 | [`ssel-40epochs`](https://huggingface.co/bioscan-ml/ssel/resolve/89cf0f91097a0cab9c464ff9a774673552fc700a/Ver_1_1/ckpt/bioscan_clip/bioscan_5m/SSEL_granularity_comparison_768d_dna_only_nonres_40epochs_seed42/last.pth?download=true) | — | [Config](ssel/assets/model_configs.json) |
| EL | 15 | [`el`](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/ckpt/bioscan_clip/bioscan_5m/UniReps_EL_no_radius_barrier_4rank_posneg_768d_nonres_gap05_15epochs_seed42/last.pth?download=true) | [DNA](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/extracted_embedding/bioscan_5m/UniReps_EL_no_radius_barrier_4rank_posneg_768d_nonres_gap05_15epochs_seed42/extracted_feature_from_test_split.hdf5?download=true) | [Config](ssel/assets/model_configs.json) |
| SEL | 15 | [`sel`](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/ckpt/bioscan_clip/bioscan_5m/UniReps_SEL_basic_no_radius_barrier_4rank_posneg_768d_nonres_gap05_15epochs_seed42/last.pth?download=true) | [DNA](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/extracted_embedding/bioscan_5m/UniReps_SEL_basic_no_radius_barrier_4rank_posneg_768d_nonres_gap05_15epochs_seed42/extracted_feature_from_test_split.hdf5?download=true) | [Config](ssel/assets/model_configs.json) |
| No direct placement | 15 | [`no-direct-placement`](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/ckpt/bioscan_clip/bioscan_5m/UniReps_SEL_full_no_direct_placement_768d_nonres_gap05_15epochs_seed42_retry_20261008/last.pth?download=true) | [DNA](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/extracted_embedding/bioscan_5m/UniReps_SEL_full_no_direct_placement_768d_nonres_gap05_15epochs_seed42_retry_20261008/extracted_feature_from_test_split.hdf5?download=true) | [Config](ssel/assets/model_configs.json) |
| Frozen labels | 15 | [`frozen-labels`](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/ckpt/bioscan_clip/bioscan_5m/UniReps_SEL_full_frozen_labels_768d_nonres_gap05_15epochs_seed42/last.pth?download=true) | [DNA](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/extracted_embedding/bioscan_5m/UniReps_SEL_full_frozen_labels_768d_nonres_gap05_15epochs_seed42/extracted_feature_from_test_split.hdf5?download=true) | [Config](ssel/assets/model_configs.json) |
| SEL + nesting | 15 | [`sel-nesting`](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/ckpt/bioscan_clip/bioscan_5m/UniReps_SEL_basic_plus_nesting_768d_nonres_gap05_15epochs_seed42/last.pth?download=true) | [DNA](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/extracted_embedding/bioscan_5m/UniReps_SEL_basic_plus_nesting_768d_nonres_gap05_15epochs_seed42/extracted_feature_from_test_split.hdf5?download=true) | [Config](ssel/assets/model_configs.json) |
| SEL + separation | 15 | [`sel-separation`](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/ckpt/bioscan_clip/bioscan_5m/UniReps_SEL_basic_plus_sibling_separation_768d_nonres_gap05_15epochs_seed42/last.pth?download=true) | [DNA](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/extracted_embedding/bioscan_5m/UniReps_SEL_basic_plus_sibling_separation_768d_nonres_gap05_15epochs_seed42/extracted_feature_from_test_split.hdf5?download=true) | [Config](ssel/assets/model_configs.json) |
| SEL + allocation | 15 | [`sel-allocation`](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/ckpt/bioscan_clip/bioscan_5m/UniReps_SEL_basic_plus_allocation_768d_nonres_gap05_15epochs_seed42/last.pth?download=true) | [DNA](https://huggingface.co/bioscan-ml/ssel/resolve/f7cceee6f90046ffdbd7b078d85238e7c7dcc038/Ver_1_0/extracted_embedding/bioscan_5m/UniReps_SEL_basic_plus_allocation_768d_nonres_gap05_15epochs_seed42/extracted_feature_from_test_split.hdf5?download=true) | [Config](ssel/assets/model_configs.json) |

The examples below use `ssel-40epochs`. The original UniReps checkpoint remains available as `ssel` (15 epochs). The same commands support every checkpoint alias above. The small JSON configs contain only settings needed for inference. Label embeddings are loaded from the trained checkpoint; no initialization or training code is needed.

The 40-epoch model reaches **99.56%** seen Species nearest-label accuracy, **82.78%** unseen-species detection and **2.52%** seen false rejection on the full validation splits (14,757 seen and 8,819 unseen queries). [Validation summary](https://huggingface.co/bioscan-ml/ssel/blob/89cf0f91097a0cab9c464ff9a774673552fc700a/Ver_1_1/ckpt/bioscan_clip/bioscan_5m/SSEL_granularity_comparison_768d_dna_only_nonres_40epochs_seed42/validation_summary.json).

## Install

Use Python 3.10. Clone the repository and install the dependencies:

```bash
git clone https://github.com/bioscan-ml/SSEL.git
cd SSEL
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This installs CPU PyTorch. To use a GPU, install the corresponding CUDA PyTorch build and pass `--device cuda` in the commands below.

## Download weights and run inference

```bash
python download_weights.py --bundle artifacts --model ssel-40epochs
python predict.py --bundle artifacts --model ssel-40epochs \
  --fasta examples/barcodes.fasta --device cpu
```

The download fetches only the selected checkpoint and taxon ID mapping, about 463 MB. The example barcodes are synthetic inputs for trying the command. Replace them with an uppercase DNA FASTA file for your own samples; BIOSCAN-5M is not needed for this step.

For each rank, the JSON output gives `nearest_label`, `containing_cones`, and `nearest_containing_label`. `unseen_species` is true when the Species cone count is zero. Nearest-label prediction minimizes the exterior angle, with the candidate label as the cone apex; it is calculated independently of whether the query lies inside that cone.

You can also load the model from Python:

```python
from ssel.model import SSELInference

model = SSELInference.from_bundle("artifacts", model="ssel-40epochs", device="cpu")
# Replace these synthetic barcodes with your DNA sequences.
barcodes = ["ACGT" * 165]
predictions = model.predict(barcodes)
```

## Download the dataset

Evaluation uses the processed BIOSCAN-5M HDF5 file, the same file used by [CLIBD](https://github.com/bioscan-ml/clibd#download-dataset). It is about 190 GB because it also contains the specimen images. You do not need it to run inference on your own barcodes.

```bash
mkdir -p data
curl -L --fail --continue-at - \
  -o data/BIOSCAN_5M.hdf5 \
  https://aspis.cmpt.sfu.ca/projects/bioscan/BIOSCAN_CLIP_for_downloading/BIOSCAN_5M.hdf5
```

If the download is interrupted, run the same command again to resume it.

The evaluator reads only the DNA barcodes, specimen IDs and taxonomic labels from these splits:

| Split | Barcodes | Species |
| --- | ---: | --- |
| `test_seen` | 39,373 | Known from training |
| `test_unseen` | 7,887 | Not seen during training |
| `val_seen` | 14,757 | Known from training |
| `val_unseen` | 8,819 | Not seen during training |

## Evaluate

### DNA classification and novel-species detection

First download the [model weights](#download-weights-and-run-inference). Then check the setup on eight barcodes from each test split:

```bash
python evaluate.py --bundle artifacts --model ssel-40epochs \
  --data data/BIOSCAN_5M.hdf5 --split test_seen test_unseen \
  --limit 8 --device cpu --output results/ssel-40epochs-check
```

Run the full test splits by removing `--limit`:

```bash
python evaluate.py --bundle artifacts --model ssel-40epochs \
  --data data/BIOSCAN_5M.hdf5 --split test_seen test_unseen \
  --device cpu --output results/ssel-40epochs-test
```

To evaluate the 15-epoch UniReps model, download it with `python download_weights.py --bundle artifacts --model ssel` and pass `--model ssel`. Use `--split val_seen val_unseen` for validation. We recommend `--device cuda` for full splits; reduce `--batch-size` (default 32) if you run out of memory. Each run needs a new `--output` directory.

The results are saved as `metrics.csv` and `metrics.json`. Each row gives a split, rank and metric, with micro and macro percentages:

| Metric | Meaning |
| --- | --- |
| `nearest_label` | The nearest label is the true label. |
| `in_cone` | The DNA embedding lies inside its true label's cone. |
| `wrong_cone` | The DNA embedding lies inside at least one other label's cone. |
| `seen_rejected` | A seen-species barcode lies outside every Species cone (false rejection). |
| `unseen_detected` | An unseen-species barcode lies outside every Species cone (novel-species detection). |

`nearest_label` and `in_cone` are undefined where the true label is absent from the training labels, such as Species in the unseen splits. Missing labels are excluded.

### Label structure

```bash
python evaluate.py --bundle artifacts --model ssel-40epochs \
  --structure-only --device cpu --output results/ssel-40epochs-labels
```

This checks Family → Order, Genus → Family and Species → Genus cones, plus same-rank cone overlap. It needs only the downloaded weights and taxon mapping, and the parent IDs supplied in this repository. Overlap is the percentage of labels whose cones overlap at least one other cone at the same rank.

## Files

- `ssel/model.py`: BarcodeBERT, the trained projection and label embeddings.
- `ssel/geometry.py`: hyperbolic coordinates and cone checks.
- `predict.py`: DNA FASTA input and predictions.
- `evaluate.py`: DNA-to-label metrics, novel-species detection and label structure.
- `download_weights.py` and `ssel/release_assets.py`: verified checkpoint downloads.
- `ssel/assets/`: checkpoint identities, inference settings and known taxonomy.

## Citation

ZeMing Gong, Austin T. Wang, Chuanqi Tang, Graham W. Taylor, Angel X. Chang, Joakim Bruslund Haurum, and Scott C. Lowe. *Hierarchical Embedding of DNA Barcode Taxonomy with Hyperbolic Entailment Cones.* UniReps, 2026.

## Acknowledgements and license

We build on [CLIBD](https://github.com/bioscan-ml/clibd/) and [BarcodeBERT](https://github.com/Kari-Genomics-Lab/BarcodeBERT). Code is released under the [MIT license](LICENSE); dataset and pretrained-model terms apply separately.

This work was supported by the Government of Canada's New Frontiers in Research Fund (NFRF) [NFRFT-2020-00073] and the Canada CIFAR AI Chairs Program.
