# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

CS 228 Project (Checkpoints 1 and 2): Mixture of Experts face anti-spoofing on CelebA-Spoof (not in the repo; see README). Done: cleaning/splits (`checkpoint1.preprocess`), face/background crop cache (`checkpoint1.crops`), EDA (`checkpoint1.eda`) and a ResNet-18 baseline (`checkpoint1.baseline`). The gated MoE (`checkpoint1.moe`), the comparison and error analysis (`checkpoint1.compare`) and the `results/` folder are done for Checkpoint 2. `src/checkpoint1/__init__.py` holds a placeholder `main()`.

## Environment

- Python 3.14, managed with `uv` (`pyproject.toml`/`uv.lock` are the source of truth). Regenerate `requirements.txt` with `uv export --no-hashes --no-dev --no-emit-project > requirements.txt`.
- The dataset root comes from `--root`/`--data-root` or `$CELEBA_SPOOF_ROOT`.
- `python -m checkpoint1.preprocess [--n-sample N|all]` writes `manifest_{train,val,test}.csv` and `dropped_samples.csv` to `data/processed/`. The EDA and baseline need these files.
- `python -m checkpoint1.crops [--n-train|--n-val|--n-test N|all]` caches 240 px face and background crops (the context crop with the face box filled with the ImageNet mean colour, `data.MASK_COLOR`) to `data/processed/crops/{face,background}/<image path>`. It picks the same seeded rows as the baseline and skips files that already exist unless `--recompute` is given. `--crop-dir` makes the baseline read from this cache. Both models are run for the report with `--epochs 1 --crop-dir data/processed/crops` on all rows, so they score the same images.
- `python -m checkpoint1.eda [--n-sample N|all]` writes figures to `outputs/figures/`, plus `image_stats.csv` (cache) and `summary.csv` to `outputs/eda/`.
- `python -m checkpoint1.baseline [--n-train|--n-val|--n-test N|all] [--epochs 3] [--recompute]` writes to `outputs/baseline/`. The model and scores are reused while `config.json` matches. DataLoader workers default to 0 when `/dev/shm` is under 1 GB (Docker's is 64 MB), since more would hang.
- `python -m checkpoint1.moe` takes the same flags as the baseline plus `--crop-dir`. It trains face and background ResNet-18 experts with a softmax gate in two stages: experts on 90% of the training subjects, then the gate alone on the held-out 10% (frozen experts, target = the expert with the lower BCE per image; `gate_history.csv`). Each expert has aux heads on spoof rows only: attack type for the face expert, illumination/environment for the background expert. It writes to `outputs/moe/` and caches like the baseline. The scores CSVs also hold each expert's score, `gate_face` and `attack_type_pred`.
- `python -m checkpoint1.compare [--baseline-dir|--moe-dir|--out-dir|--crop-dir]` reads both models' scores CSVs (they must hold the same rows) and writes the metric tables (val and test; each MoE expert also scored alone), per-attack/condition error rates, gate weights, aux attack-type accuracy, gate routing when the experts disagree (`routing.csv`) and the error analysis (worst MoE errors, FAR per attack type × illumination, which experts were right) to `outputs/compare/`, with figures in `outputs/compare/figures/`. The failure examples figure needs the crop cache.
- `python -m checkpoint1.demo [--crop-dir|--types|--paths]` loads both `model.pt` files and scores a few test images from the crop cache one by one (one per type in `DEFAULT_TYPES`, then the worst MoE false accept from `results/compare/failures.csv`), printing each model's P(spoof), the expert scores and gate weight, and writing `outputs/demo/demo.png`.
- Notebooks `preprocessing`, `eda`, `baseline` and `moe` (MoE + compare) call the code above and hold all report numbers. The baseline and moe notebooks default to the full 1-epoch cached runs. Execute them with `uv run jupyter nbconvert --execute`.
- `bash scripts/collect_results.sh` copies configs, logs, scores, tables and figures (no `model.pt`) from `outputs/` to the committed `results/`.
- No tests or linter.

## Conventions

- Keep the code simple and readable. Use descriptive variable names, few comments, and only what the checkpoint spec asks for.
- Package code goes in `src/checkpoint1/`, datasets in `data/`, notebooks in `notebooks/`, results in `outputs/`.
