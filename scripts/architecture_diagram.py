"""Draw the system architecture figure of the report (input, preprocessing, experts, gate, decision).

Usage (from the repo root): uv run python scripts/architecture_diagram.py [--out-dir local/figures]
Writes architecture.pdf and architecture.png.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PLAIN = "#f2f2f2"
EXPERT = "#dbe8f6"
GATE = "#fde3c4"
FONT_SIZE = 6.5


def box(axis, x, y, width, height, text, color=PLAIN, bold_edge=False):
    """A rounded box with its lower-left corner at (x, y); returns its (left, right, bottom, top, centre y)."""
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.3,rounding_size=0.8",
                                  facecolor=color, edgecolor="black", linewidth=1.2 if bold_edge else 0.6))
    axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=FONT_SIZE, linespacing=1.3)
    return {"left": x, "right": x + width, "bottom": y, "top": y + height, "x": x + width / 2, "y": y + height / 2}


def arrow(axis, start, end):
    axis.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "linewidth": 0.7, "color": "black"})


def draw(out_dir):
    fig, axis = plt.subplots(figsize=(7.16, 3.0), layout="constrained")
    axis.set(xlim=(-1, 101), ylim=(-6, 50))
    axis.axis("off")

    for x, title in ((5.5, "Input"), (29, "Preprocessing"), (55, "Feature extraction"), (85, "Classifier")):
        axis.text(x, 48.5, title, ha="center", va="center", fontsize=FONT_SIZE + 1, fontweight="bold")

    image = box(axis, 0, 13.5, 11.5, 13, "CelebA-Spoof\nRGB image\n+ face box\n(_BB.txt, scaled\nto image pixels)")

    face_crop = box(axis, 13.5, 26, 15, 8, "Face crop\nbox × 1.3")
    context_crop = box(axis, 13.5, 6, 15, 8, "Context crop\nbox × 2.5, face filled\nwith ImageNet mean")
    face_resize = box(axis, 31, 25, 14.5, 10, "240 px bicubic\ntrain: flip, random 224\neval: centre 224\nImageNet mean/std")
    context_resize = box(axis, 31, 5, 14.5, 10, "240 px bicubic\ntrain: flip, random 224\neval: centre 224\nImageNet mean/std")

    face_expert = box(axis, 48, 26, 14, 8, "Face expert\nResNet-18 → $h_f$ (512)", EXPERT)
    background_expert = box(axis, 48, 6, 14, 8, "Background expert\nResNet-18 → $h_b$ (512)", EXPERT)
    face_aux = box(axis, 48, 39, 14, 5, "aux: attack type (10)\nspoof images only")
    background_aux = box(axis, 48, -5.5, 14, 6.5, "aux: illumination (4),\nenvironment (2)\nspoof images only")

    face_head = box(axis, 66, 27, 10, 6, "spoof head\n512 → 1: $z_f$")
    background_head = box(axis, 66, 7, 10, 6, "spoof head\n512 → 1: $z_b$")
    gate = box(axis, 66, 15.5, 14, 9, "Gate MLP on $[h_f; h_b]$\n1024 → 64 → 2\nReLU, softmax → $g$", GATE, bold_edge=True)
    fusion = box(axis, 84, 15, 16, 10, "$z = g\\,z_f + (1-g)\\,z_b$\n$P(\\mathrm{spoof}) = \\sigma(z)$\nspoof if $\\geq 0.5$")

    arrow(axis, (image["right"], image["y"] + 2), (face_crop["left"], face_crop["y"]))
    arrow(axis, (image["right"], image["y"] - 2), (context_crop["left"], context_crop["y"]))
    arrow(axis, (face_crop["right"], face_crop["y"]), (face_resize["left"], face_resize["y"]))
    arrow(axis, (context_crop["right"], context_crop["y"]), (context_resize["left"], context_resize["y"]))
    arrow(axis, (face_resize["right"], face_resize["y"]), (face_expert["left"], face_expert["y"]))
    arrow(axis, (context_resize["right"], context_resize["y"]), (background_expert["left"], background_expert["y"]))
    arrow(axis, (face_expert["x"], face_expert["top"]), (face_aux["x"], face_aux["bottom"]))
    arrow(axis, (background_expert["x"], background_expert["bottom"]), (background_aux["x"], background_aux["top"]))
    arrow(axis, (face_expert["right"], face_expert["y"]), (face_head["left"], face_head["y"]))
    arrow(axis, (background_expert["right"], background_expert["y"]), (background_head["left"], background_head["y"]))
    arrow(axis, (face_expert["right"], face_expert["bottom"] + 1), (gate["left"], gate["top"] - 2))
    arrow(axis, (background_expert["right"], background_expert["top"] - 1), (gate["left"], gate["bottom"] + 2))
    arrow(axis, (face_head["right"], face_head["y"]), (fusion["left"] + 2, fusion["top"]))
    arrow(axis, (background_head["right"], background_head["y"]), (fusion["left"] + 2, fusion["bottom"]))
    arrow(axis, (gate["right"], gate["y"]), (fusion["left"], fusion["y"]))

    axis.text(gate["x"], 36.5, "Stage 2: gate trained alone on 10%\nheld-out training subjects,\nexperts frozen",
              ha="center", va="center", fontsize=FONT_SIZE - 0.5, color="#a55a00", fontstyle="italic")
    axis.text(92, 4, "No template storage:\npresentation attack detection,\nnothing is enrolled",
              ha="center", va="center", fontsize=FONT_SIZE - 0.5, color="#555555")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "architecture.pdf")
    fig.savefig(out_dir / "architecture.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Draw the system architecture figure.")
    parser.add_argument("--out-dir", default="local/figures")
    args = parser.parse_args()
    draw(args.out_dir)


if __name__ == "__main__":
    main()
