"""Inference demo: score a few test images with the trained baseline and MoE, one by one.

    uv run python -m checkpoint1.demo [--crop-dir data/processed/crops] [--types Live Phone ...] [--paths ...]

Needs the model.pt files of checkpoint1.baseline and checkpoint1.moe and the checkpoint1.crops cache.
By default it shows one seeded test image per type in DEFAULT_TYPES, then the worst MoE false accept.
Prints a short block per image and writes demo.png (face and background crops with the MoE decision) to --out-dir.
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torchvision import transforms

from checkpoint1 import data
from checkpoint1.baseline import IMAGENET_MEAN, IMAGENET_STD, THRESHOLD, build_model, pick_device
from checkpoint1.eda import save
from checkpoint1.moe import MoE

DEFAULT_TYPES = ["Live", "Photo", "A4", "PC", "Phone", "Upper Body Mask"]
TYPE_IDS = {name: type_id for type_id, name in data.SPOOF_TYPES.items()}


@dataclass
class DemoResult:
    """What both models say about one image (P = P(spoof); spoof if P >= 0.5)."""
    baseline: float
    moe: float
    face_expert: float
    background_expert: float
    gate_face: float
    attack_type_pred: str
    milliseconds: float


class DemoScorer:
    """The trained baseline and MoE in eval mode, scoring one image at a time from the crop cache."""

    def __init__(self, baseline_dir, moe_dir, crop_dir, device):
        self.crop_dir = crop_dir
        self.device = device
        self.baseline = self.load(build_model(), baseline_dir)
        self.moe = self.load(MoE(), moe_dir)
        self.transform = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor(),
                                             transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def load(self, model, model_dir):
        model.load_state_dict(torch.load(Path(model_dir) / "model.pt", map_location=self.device))
        return model.to(self.device).eval()

    def crop_tensor(self, row, kind):
        image = data.load_image(None, row, kind, side=240, crop_dir=self.crop_dir)
        return self.transform(image).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def score(self, row):
        """Score one row (only its path is read) with both models; the time covers the two forward passes."""
        face, background = self.crop_tensor(row, "face"), self.crop_tensor(row, "background")
        start = time.perf_counter()
        baseline_logit = self.baseline(face).squeeze()
        outputs = self.moe(face, background)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        milliseconds = (time.perf_counter() - start) * 1000
        attack_type = outputs["aux"]["attack_type"].argmax(dim=1).item() + 1
        return DemoResult(baseline=torch.sigmoid(baseline_logit).item(),
                          moe=torch.sigmoid(outputs["logit"]).item(),
                          face_expert=torch.sigmoid(outputs["face_logit"]).item(),
                          background_expert=torch.sigmoid(outputs["background_logit"]).item(),
                          gate_face=outputs["gate"][0, 0].item(),
                          attack_type_pred=data.SPOOF_TYPES[attack_type],
                          milliseconds=milliseconds)


def pick_rows(scores, failures, types, paths, seed):
    """The rows to show: the given paths, or one seeded row per type then the worst MoE false accept."""
    if paths:
        return scores[scores["path"].isin(paths)]
    rows = [scores[scores["spoof_type"] == TYPE_IDS[name]].sample(n=1, random_state=seed) for name in types]
    worst_false_accept = failures.loc[failures["kind"] == "false accept", "path"].iloc[0]
    rows.append(scores[scores["path"] == worst_false_accept])
    return pd.concat(rows)


def decision(score):
    return "SPOOF" if score >= THRESHOLD else "LIVE"


def is_correct(score, is_spoof):
    return (score >= THRESHOLD) == bool(is_spoof)


def verdict(score, is_spoof):
    """Plain-English outcome of one decision."""
    if is_correct(score, is_spoof):
        return "correct"
    return "WRONG: attack let in" if is_spoof else "WRONG: real person rejected"


def print_header(device, n_images):
    print(f"Running on {device}. Both models loaded.")
    print(f"Each model gives a spoof score from 0 (real person) to 1 (attack); {THRESHOLD} or more means SPOOF.")
    print(f"Scoring {n_images} test images the models never trained on.\n")


def print_result(number, n_images, row, result):
    label = data.SPOOF_TYPES[row["spoof_type"]]
    truth = "real person" if label == "Live" else f"{label} attack"
    print(f"── Image {number}/{n_images}: {truth} " + "─" * max(1, 40 - len(truth)))
    print(f"   Baseline (one model, face only)   score {result.baseline:.3f} → {decision(result.baseline):<5}  "
          f"{verdict(result.baseline, row['is_spoof'])}")
    print(f"   MoE (two experts + gate)          score {result.moe:.3f} → {decision(result.moe):<5}  "
          f"{verdict(result.moe, row['is_spoof'])}")
    print(f"      face expert says        {result.face_expert:.3f} → {decision(result.face_expert)}")
    print(f"      background expert says  {result.background_expert:.3f} → {decision(result.background_expert)}")
    print(f"      gate trusts             face {result.gate_face:.0%}, background {1 - result.gate_face:.0%}")
    if result.moe >= THRESHOLD:
        print(f"      guessed attack type     {result.attack_type_pred}")
    print(f"   ({result.milliseconds:.1f} ms for both models)\n")


def section_banner(is_spoof):
    title = "ATTACKS  (right answer: SPOOF)" if is_spoof else "REAL PEOPLE  (right answer: LIVE)"
    print("═" * 60 + f"\n  {title}\n" + "═" * 60 + "\n")


def draw_column(axes_column, row, result, crop_dir):
    """Face crop over background crop of one image, captioned with the MoE decision; errors framed in red."""
    correct = is_correct(result.moe, row["is_spoof"])
    for axis, kind in zip(axes_column, ("face", "background")):
        axis.imshow(data.load_image(None, row, kind, side=240, crop_dir=crop_dir))
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("black" if correct else "red")
            spine.set_linewidth(1 if correct else 3)
    label = data.SPOOF_TYPES[row["spoof_type"]]
    truth = "Real person" if label == "Live" else f"{label} attack"
    axes_column[0].set_title(f"{truth}\nMoE says {decision(result.moe)}\n{'correct' if correct else 'WRONG'}",
                             fontsize=10, color="black" if correct else "red")
    axes_column[1].set_xlabel(f"gate trusts\nface {result.gate_face:.0%}\nbackground {1 - result.gate_face:.0%}",
                              fontsize=9)


def fig_demo(rows, results, crop_dir, out_dir):
    """The real people and the attacks as two separate panels, one column per image."""
    groups = [(title, [(row, result) for row, result in zip(rows, results) if row["is_spoof"] == is_spoof])
              for title, is_spoof in (("Real people", 0), ("Attacks", 1))]
    groups = [(title, members) for title, members in groups if members]
    fig = plt.figure(figsize=(2 * len(rows) + 1, 5.5), layout="constrained")
    panels = fig.subfigures(1, len(groups), width_ratios=[len(members) for _, members in groups], wspace=0.06,
                            squeeze=False)[0]
    for panel, (title, members) in zip(panels, groups):
        panel.set_facecolor("#f2f2f2")
        panel.suptitle(title, fontsize=13, fontweight="bold")
        axes = panel.subplots(2, len(members), squeeze=False)
        for column, (row, result) in enumerate(members):
            draw_column(axes[:, column], row, result, crop_dir)
        for axis, name in zip(axes[:, 0], ["Face expert sees", "Background expert sees"]):
            axis.set_ylabel(name, fontsize=10)
    save(fig, out_dir, "demo", "MoE decisions on test images (red = wrong)")


def main():
    parser = argparse.ArgumentParser(description="Score a few test images with the trained baseline and MoE.")
    parser.add_argument("--baseline-dir", default="outputs/baseline")
    parser.add_argument("--moe-dir", default="outputs/moe")
    parser.add_argument("--crop-dir", default="data/processed/crops", help="checkpoint1.crops cache")
    parser.add_argument("--scores", default="results/moe/scores_test.csv", help="test rows to pick images from")
    parser.add_argument("--failures", default="results/compare/failures.csv", help="source of the worst false accept")
    parser.add_argument("--types", nargs="+", default=DEFAULT_TYPES, choices=list(TYPE_IDS))
    parser.add_argument("--paths", nargs="+", default=None, help="score these image paths instead")
    parser.add_argument("--out-dir", default="outputs/demo")
    parser.add_argument("--seed", type=int, default=data.SEED)
    parser.add_argument("--pause", type=float, default=3, help="seconds between images")
    args = parser.parse_args()

    scores = pd.read_csv(args.scores)
    rows = pick_rows(scores, pd.read_csv(args.failures), args.types, args.paths, args.seed)
    rows = rows.sort_values("is_spoof", kind="stable").to_dict("records")  # real people first, then attacks
    device = pick_device()
    scorer = DemoScorer(args.baseline_dir, args.moe_dir, args.crop_dir, device)
    scorer.score(rows[0])  # warm-up, so the first printed time has no CUDA start-up cost
    print_header(device, len(rows))
    results = []
    for number, row in enumerate(rows, start=1):
        if number == 1 or row["is_spoof"] != rows[number - 2]["is_spoof"]:
            section_banner(row["is_spoof"])
        results.append(scorer.score(row))
        print_result(number, len(rows), row, results[-1])
        time.sleep(args.pause)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    fig_demo(rows, results, args.crop_dir, args.out_dir)
    print(f"\nwrote {Path(args.out_dir) / 'demo.png'}")


if __name__ == "__main__":
    main()
