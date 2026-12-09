# CS 228 Project: Mixture of Experts Face Anti-Spoofing

## Setup
```bash
uv sync                            # or: python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
export CELEBA_SPOOF_ROOT=/path/to/CelebA_Spoof
```

## Dataset (CelebA-Spoof)
[CelebA-Spoof](https://github.com/ZhangYuanhan-AI/CelebA-Spoof) is for non-commercial research only
and is not included in this repository.

**Browser:** download every part (`CelebA_Spoof.zip.001`, `.002`, …) from the Google Drive folder linked in the
[CelebA-Spoof README](https://github.com/ZhangYuanhan-AI/CelebA-Spoof#dataset-downloads) into one folder, then
run `7z x CelebA_Spoof.zip.001`. This needs about 2x the ~80 GB archive size in free space.

**Script:** install [rclone](https://rclone.org/install/), run `rclone config` and create a remote named `gdrive`
(storage `drive`, scope `drive.readonly`), then:
```bash
bash scripts/fetch_data.sh data/raw/celeba_spoof
```

The folder that `CELEBA_SPOOF_ROOT` points to must contain `Data/` and `metas/intra_test/{train,test}_label.json`.

## Running
Use seed 228 for every step.

| Step | Command | Notebook |
|---|---|---|
| Cleaning, splits | `uv run python -m checkpoint1.preprocess --out data/processed` | `notebooks/preprocessing.ipynb` |
| Crop cache | `uv run python -m checkpoint1.crops --n-train all --n-val all --n-test all` | `notebooks/preprocessing.ipynb` |
| EDA | `uv run python -m checkpoint1.eda --n-sample all` | `notebooks/eda.ipynb` |
| Baseline | `uv run python -m checkpoint1.baseline --n-train all --n-val all --n-test all --epochs 1 --crop-dir data/processed/crops` | `notebooks/baseline.ipynb` |
| Mixture of Experts | `uv run python -m checkpoint1.moe --n-train all --n-val all --n-test all --epochs 1 --crop-dir data/processed/crops` | `notebooks/moe.ipynb` |
| Compare baseline and MoE, error analysis | `uv run python -m checkpoint1.compare` | `notebooks/moe.ipynb` |
| Inference demo (a few test images) | `uv run python -m checkpoint1.demo --crop-dir data/processed/crops` | |

Run `checkpoint1.preprocess` before the notebooks and the baseline. `checkpoint1.crops` saves the face crop and the
background crop (the context crop with the face filled with the ImageNet mean colour) of each row as 240 px JPEGs, so training does not decode
full images. Pass the same `--n-*` sizes to it as to the models; without `--crop-dir`, the models crop the full images. Each script accepts `--help`. For a quick test, pass a
small `--n-sample` (or `--n-train/--n-val/--n-test`) and a separate output folder, e.g. under `outputs/smoke/`.

## Settings
Both models use seed 228 for the data subsets, loader shuffling, augmentation and `torch`/`numpy`/`random`, and are
trained for 1 epoch on all training rows from the crop cache. The MoE is trained in two stages: the experts (with a
first gate) on 90% of the training subjects, then the gate alone on the other 10%, whose faces the experts have not
seen, so it learns from real expert mistakes which expert to trust.

| Setting | Value |
|---|---|
| Backbone | ResNet-18, ImageNet weights (`IMAGENET1K_V1`); the MoE has one per expert |
| Input | 240 px crop, random 224 px crop and horizontal flip for training, centre crop for evaluation, ImageNet mean/std |
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-4, batch size 64 |
| Loss | BCE with the spoof class weighted by #live / #spoof; the MoE adds 0.5 x each expert's BCE and 0.1 x the aux cross entropies (attack type; illumination and environment), on spoof images only |
| Gate | MLP on both experts' 512-d features, 1024 -> 64 -> 2 with ReLU and softmax, weighting the two spoof logits |
| Gate training (stage 2) | experts frozen; 10% of the training subjects held out (seeded); loss = fused BCE + cross entropy of the gate against the expert with the lower BCE on each image; AdamW, learning rate 1e-3, 3 epochs |
| Model selection | the epoch with the best validation AUC (in each MoE stage) |
| Decision | spoof if P(spoof) >= 0.5 |

## Results
`results/` holds the configs, training logs (`history.csv`, and `gate_history.csv` for the MoE gate), val/test scores, metric tables and figures of the baseline,
the MoE, the comparison and the EDA. `bash scripts/collect_results.sh` copies them from `outputs/`. The model
checkpoints are not committed; the training commands above rebuild them (about 15 min for the baseline and 40 min
for the MoE on an RTX 3070 laptop GPU). The comparison and error analysis can be regenerated from the committed scores:
```bash
uv run python -m checkpoint1.compare --baseline-dir results/baseline --moe-dir results/moe --out-dir outputs/compare_check
```
`uv run python scripts/architecture_diagram.py --out-dir <dir>` draws the architecture figure (Fig. 1) as PDF and PNG.
