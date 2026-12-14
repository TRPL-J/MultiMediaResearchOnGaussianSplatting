# Does a Matching-Aware Low-Light Enhancer Improve COLMAP Poses?

Code, notebooks, result tables and paper source for the study of whether a small
enhancer trained for matchability beats unmodified Zero-DCE on COLMAP pose error.
We fine-tune Zero-DCE with a Denoising Branch and a zero-reference Consistency Loss
on warped pairs of dark images, then score the result with COLMAP on the five LOM scenes.
The paper reports a negative result: no condition met the pre-set success rule.

Paper: `paper/main.pdf` (source: `paper/main.tex`).

## What is in this repository

| Path | Contents |
|---|---|
| `dark2pc/` | The method: warped pairs, Consistency Loss, training loop, config |
| `Zero-DCE_code/` | Zero-DCE (`model.py`, `Myloss.py`, `dataloader.py`, `lowlight_train.py`, `lowlight_test.py`) and our enhancer `nimbus.py` (Denoising Branch with the correction cap `max_correction`). `snapshots/Epoch99.pth` holds the pretrained Zero-DCE weights that training starts from |
| `notebooks/` | The experiments, one notebook per stage (see below) |
| `results/tables/` | The CSVs behind the paper's tables |
| `paper/` | LaTeX source, bibliography and figures |
| `scripts/make_code_zip.sh` | Builds the `Zero-DCE_code.zip` that the notebooks load |

## Data (not included)

Download both datasets yourself and keep their licences.

- LOL-v1 (training and held-out gate): use `our485/low` for training and `eval15/low` for the held-out gate. Only the `low` folders are read, so no well-lit image enters training.
- LOM (the five scenes bike, buu, chair, shrub, sofa): from the [Aleth-NeRF repository](https://github.com/cuiziteng/Aleth-NeRF). Each scene needs `low/` (dark images) and the normal-light COLMAP poses used as the reference (`colmap_sparse` / `colmap_text`).

Expected layout:

```
data/
  LOL/our485/low/   LOL/eval15/low/
  LOM/<scene>/low/  LOM/<scene>/colmap_sparse/ (or colmap_text/)  ...
```

## Reproducing the results

The notebooks were run on Google Colab with a GPU and keep their files on Google Drive.
They expect this layout under `MyDrive/Colab Notebooks/NimbusCNN/`:

```
data/Zero-DCE_code.zip      <- build it with scripts/make_code_zip.sh
data/LOL/...                <- as above
data/LOM/...                <- as above
```

Results are written to `results/` in that same Drive folder. If your Drive path differs, edit `PROJECT_DIR` at the top of each notebook.

1. Build the code zip and upload it to Drive:
   ```bash
   ./scripts/make_code_zip.sh        # writes Zero-DCE_code.zip
   ```
2. Baseline enhancers. `notebooks/compare_enhancers.ipynb` writes the images for the Off-the-shelf Zero-DCE and Architecture-only conditions to `results/compare/`.
3. Train the models. Each notebook trains, runs the held-out gate on LOL `eval15`, and writes enhanced LOM images:
   - `train_full.ipynb`: the first Full model (cap 0.1, 20 epochs). Set `CHOSEN = "A"` in section 5 to reproduce the paper's Full model (`full2_A`).
   - `blur_ablations.ipynb`: the 3-epoch ablations, including cap 0.02.
   - `blur_cap_sweep.ipynb`: caps 0.02, 0.04, 0.06 at 3 epochs.
   - `blur_cap_sweep_e20.ipynb`: the same caps at 20 epochs (the paper's main comparison).
   - `denoise_zero_dce.ipynb`: the Zero-DCE + DRUNet denoiser baselines (not in the paper's main tables).
4. COLMAP and pose scoring. `notebooks/colmap_compare.ipynb` runs pycolmap 4.2.1 (default SIFT, exhaustive matching, one shared camera, mapper seeds 0, 1 and 2) on every condition and scene. It aligns the poses to LOM's normal-light poses with a similarity transform (Umeyama) and writes `metrics.csv`. Tables report the median over the three seeds.
5. Paper. The figures in `paper/` are the finished PDFs, and the numbers in them come from the tables in `main.tex`. To rebuild the paper:
   ```bash
   cd paper
   pdflatex main && bibtex main && pdflatex main && pdflatex main
   ```

Training settings used in the paper: LOL-v1 low-light half only, batch size 4, learning rate 1e-4, seed 0, 256 px, Zero-DCE curve layers frozen, correction cap in {0.02, 0.04, 0.06} (first model 0.1), 3 or 20 epochs, last epoch kept. See `dark2pc/config.py` for every setting.

### Checking the numbers without rerunning anything

`results/tables/` holds the notebooks' output CSVs:

| File | Content |
|---|---|
| `metrics.csv`, `e20_metrics.csv` | One row per scene, condition and seed |
| `table*.csv`, `e20_table*.csv` | Per-condition tables (median over seeds); `*_all_scenes` and `*_common_scenes` are the two scene sets |
| `ablation_table.csv`, `cap_sweep_table.csv`, `cap_sweep_e20_table.csv` | Held-out gate measurements (keypoints, band power, color shift) |

## Local setup

```bash
python -m venv .venv && source .venv/bin/activate   # use Python 3.10-3.12
pip install -r requirements.txt
```

Training needs a GPU (the Full variant uses about 2.7 GiB per 256 px image).

## Known limits

- Each setting was trained once (seed 0); only the COLMAP mapper seed varies.
- Package versions other than pycolmap were not recorded, so `requirements.txt` gives lower bounds.
- The trained enhancer checkpoints are not in this repository. Retraining reproduces them up to GPU nondeterminism.
- The pose reference is COLMAP on the normal-light images, so errors measure agreement with that result.

## Licence and credits

- Zero-DCE (`model.py`, `Myloss.py`, `dataloader.py`, `lowlight_train.py`, `lowlight_test.py`, `snapshots/Epoch99.pth`) is by Guo et al. ([project page](https://li-chongyi.github.io/Proj_Zero-DCE.html)). The authors state it is **for non-commercial use only**. Our additions are `nimbus.py` and `dark2pc/`.
- LOM comes from Aleth-NeRF (Cui et al.); LOL-v1 from Wei et al. See their pages for terms.
- Our own code (`dark2pc/`, `nimbus.py`, the notebooks, and the script in `scripts/`) is released under the MIT licence, see `LICENSE`. Keep the copyright notice when you reuse it. This does not cover the Zero-DCE files above, which stay under their authors' non-commercial terms.
