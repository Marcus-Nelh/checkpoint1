"""Cache the face and background crops of the manifest rows as small JPEGs, so training reads no full images.

    uv run python -m checkpoint1.crops [--manifest-dir data/processed] [--out data/processed/crops]
        [--n-train N|all] [--n-val N|all] [--n-test N|all] [--side 240] [--seed 228] [--recompute]

Rows are chosen like checkpoint1.baseline (same subset, sizes and seed), so the cache holds exactly the
rows the models use. Writes <out>/face/<image path> and <out>/background/<image path>; files that already
exist are skipped unless --recompute is given. Also writes outputs/figures/crop_examples.png.
"""

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from tqdm import tqdm

from checkpoint1 import data
from checkpoint1.baseline import DEFAULT_SIZES, SPLITS, parse_size, subset
from checkpoint1.eda import save

KINDS = ("face", "background")
JPEG_QUALITY = 95


def write_crops(task):
    """Write the face and background crops of one row (only missing ones unless recompute). Returns how many were written."""
    root, crop_dir, row, side, recompute = task
    written = 0
    for kind in KINDS:
        path = data.crop_path(crop_dir, row, kind)
        if path.exists() and not recompute:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        data.load_crop(root, row, kind, side).save(path, quality=JPEG_QUALITY)
        written += 1
    return written


def fig_crop_examples(manifest, root, fig_dir, seed=data.SEED):
    """One live row and one row per attack type, each as full image | face crop | background crop."""
    examples = manifest.groupby("spoof_type").sample(n=1, random_state=seed).sort_values("spoof_type")
    fig, axes = plt.subplots(3, len(examples), figsize=(7, 2.4), layout="constrained")
    for column, row in enumerate(examples.to_dict("records")):
        with Image.open(Path(root) / row["path"]) as image:
            full_image = image.convert("RGB")
        images = [full_image, data.load_crop(root, row, "face"), data.load_crop(root, row, "background")]
        for axis, image in zip(axes[:, column], images):
            axis.imshow(image)
            axis.set_xticks([])
            axis.set_yticks([])
        axes[0, column].set_title(data.SPOOF_TYPES[row["spoof_type"]], fontsize=5)
    for axis, name in zip(axes[:, 0], ["Full image", "Face", "Background"]):
        axis.set_ylabel(name, fontsize=6)
    save(fig, fig_dir, "crop_examples", "Expert inputs per presentation type")


def main():
    parser = argparse.ArgumentParser(description="Cache face and background crops for CelebA-Spoof.")
    parser.add_argument("--data-root", default=None, help="CelebA_Spoof folder (default: $CELEBA_SPOOF_ROOT)")
    parser.add_argument("--manifest-dir", default="data/processed")
    parser.add_argument("--out", default="data/processed/crops")
    parser.add_argument("--fig-dir", default="outputs/figures")
    for split in SPLITS:
        parser.add_argument(f"--n-{split}", type=parse_size, default=DEFAULT_SIZES[split],
                            help=f"{split} images: N or 'all' (default {DEFAULT_SIZES[split]:,})")
    parser.add_argument("--side", type=int, default=240, help="crop side in pixels (the models crop 224 from it)")
    parser.add_argument("--seed", type=int, default=data.SEED)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--recompute", action="store_true", help="rewrite crops that already exist")
    args = parser.parse_args()

    root = data.check_data_root(args.data_root)
    Path(args.fig_dir).mkdir(parents=True, exist_ok=True)
    sizes = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    manifests = {}
    for split in SPLITS:
        manifest = pd.read_csv(Path(args.manifest_dir) / f"manifest_{split}.csv")
        manifests[split] = subset(manifest, sizes[split], args.seed)
        print(f"{split}: {len(manifests[split]):,} rows")

    rows = pd.concat(manifests.values()).to_dict("records")
    tasks = [(str(root), args.out, row, args.side, args.recompute) for row in rows]
    with Pool(args.workers) as pool:
        written = sum(tqdm(pool.imap(write_crops, tasks, chunksize=64), total=len(tasks), desc="write crops"))
    print(f"wrote {written:,} crops to {args.out} ({len(rows) * len(KINDS) - written:,} already cached)")

    fig_crop_examples(manifests["train"], root, args.fig_dir, args.seed)


if __name__ == "__main__":
    main()
