"""Compare the baseline and the Mixture of Experts on the same val and test rows.

    uv run python -m checkpoint1.compare [--baseline-dir outputs/baseline] [--moe-dir outputs/moe]
        [--out-dir outputs/compare] [--crop-dir data/processed/crops]

Needs the scores CSVs written by checkpoint1.baseline and checkpoint1.moe. Each expert of the MoE is also
scored on its own. Writes summary.csv, per_attack.csv, per_condition.csv, gate.csv, attack_type_accuracy.csv
and the error analysis (failures.csv, far_type_illumination.csv, expert_agreement.csv, routing.csv) to --out-dir, and the
figures to --out-dir/figures. The failure examples figure reads crops from --crop-dir (checkpoint1.crops).
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from checkpoint1 import data
from checkpoint1.baseline import THRESHOLD, eer, fig_far_frr, metrics, per_group
from checkpoint1.eda import save

MODELS = {"Baseline": "score_baseline", "MoE": "score_moe",
          "Face expert": "score_face", "Background expert": "score_background"}
MODEL_COLORS = {"Baseline": "#1baf7a", "MoE": "#6250d6", "Face expert": "#eda100", "Background expert": "#e87ba4"}
MODEL_STYLES = {"Baseline": "-", "MoE": "-", "Face expert": "--", "Background expert": "--"}


def load_scores(baseline_dir, moe_dir, split):
    """Baseline and MoE scores of one split in one frame. Exits if the two files do not hold the same rows."""
    baseline_scores = pd.read_csv(Path(baseline_dir) / f"scores_{split}.csv")
    moe_scores = pd.read_csv(Path(moe_dir) / f"scores_{split}.csv")
    if len(baseline_scores) != len(moe_scores) or (baseline_scores["path"] != moe_scores["path"]).any():
        sys.exit(f"{split}: the baseline and MoE scores are not on the same rows; rerun both with the same --n-* and seed")
    scores = moe_scores.rename(columns={"score": "score_moe"})
    scores.insert(scores.columns.get_loc("score_moe"), "score_baseline", baseline_scores["score"])
    return scores


def with_score(scores, column):
    """The scores with column copied to "score", which metrics() and per_group() read."""
    return scores.assign(score=scores[column])


def summary(scores_by_split):
    """Per split and model: AUC, EER and the metrics at threshold 0.5 and at the EER threshold."""
    rows = []
    for split, scores in scores_by_split.items():
        for model, column in MODELS.items():
            auc = roc_auc_score(scores["is_spoof"], scores[column])
            model_eer, eer_threshold = eer(scores["is_spoof"], scores[column])
            for threshold in (THRESHOLD, eer_threshold):
                rows.append({"split": split, "model": model, "AUC": round(auc, 5), "EER": f"{model_eer:.2%}",
                             **metrics(with_score(scores, column), threshold)})
    return pd.DataFrame(rows)


def per_attack(scores):
    """Error rate per presentation type at threshold 0.5 for the baseline and the MoE (FAR for attacks, FRR for live)."""
    tables = [per_group(with_score(scores, MODELS[model]), "spoof_type", data.SPOOF_TYPES).assign(model=model)
              for model in ("Baseline", "MoE")]
    return pd.concat(tables, ignore_index=True)


def per_condition(scores):
    """Error rate per illumination and per environment at threshold 0.5 for the baseline and the MoE."""
    tables = []
    for column, names in (("illumination", data.ILLUMINATION), ("environment", data.ENVIRONMENT)):
        for model in ("Baseline", "MoE"):
            table = per_group(with_score(scores, MODELS[model]), column, names).rename(columns={column: "value"})
            tables.append(table.assign(condition=column, model=model))
    return pd.concat(tables, ignore_index=True)[["condition", "value", "model", "rate", "errors", "total", "error_rate"]]


def gate_by_group(scores):
    """Mean and median face-expert gate weight per presentation type and per illumination."""
    tables = []
    for column, names in (("spoof_type", data.SPOOF_TYPES), ("illumination", data.ILLUMINATION)):
        table = scores.groupby(column)["gate_face"].agg(["count", "mean", "median"]).reset_index()
        table[column] = table[column].map(names)
        tables.append(table.rename(columns={column: "value"}).assign(group=column))
    return pd.concat(tables, ignore_index=True)[["group", "value", "count", "mean", "median"]]


def attack_type_accuracy(scores):
    """How often the face expert's aux head names the right attack type, per type and overall (spoof rows only)."""
    spoof = scores[scores["is_spoof"] == 1]
    correct = spoof["attack_type_pred"] == spoof["spoof_type"]
    table = correct.groupby(spoof["spoof_type"]).agg(["sum", "count"]).reset_index()
    table["spoof_type"] = table["spoof_type"].map(data.SPOOF_TYPES)
    table.loc[len(table)] = ["All attacks", correct.sum(), len(correct)]
    table = table.rename(columns={"sum": "correct", "count": "total"})
    table["accuracy"] = table["correct"] / table["total"]
    return table


# ----------------------------------------------------------------------------- error analysis

def is_correct(scores, column):
    """Whether the model in column classifies each row correctly at threshold 0.5."""
    return (scores[column] >= THRESHOLD) == (scores["is_spoof"] == 1)


def failures(scores, n_per_kind=20):
    """The MoE's worst errors: attacks with the lowest scores and live faces with the highest, ties broken by path."""
    spoof = scores["is_spoof"] == 1
    wrong = ~is_correct(scores, "score_moe")
    false_accepts = scores[spoof & wrong].sort_values(["score_moe", "path"]).head(n_per_kind)
    false_rejects = scores[~spoof & wrong].sort_values(["score_moe", "path"], ascending=[False, True]).head(n_per_kind)
    table = pd.concat([false_accepts.assign(kind="false accept"), false_rejects.assign(kind="false reject")])
    table["spoof_type"] = table["spoof_type"].map(data.SPOOF_TYPES)
    table["illumination"] = table["illumination"].map(data.ILLUMINATION)
    table["environment"] = table["environment"].map(data.ENVIRONMENT)
    columns = ["kind", "path", "spoof_type", "illumination", "environment", *MODELS.values(), "gate_face"]
    return table[columns].reset_index(drop=True)


def routing(scores_by_split):
    """Per split: rows where the two experts disagree at 0.5, how many of them the gate weights toward the right
    expert and the MoE gets right, and the MoE's errors against a perfect gate's (rows where both experts are wrong)."""
    rows = []
    for split, scores in scores_by_split.items():
        face_right = is_correct(scores, "score_face")
        background_right = is_correct(scores, "score_background")
        disagree = face_right != background_right
        gate_toward_face = scores["gate_face"] > 0.5
        rows.append({"split": split, "experts_disagree": disagree.sum(),
                     "gate_toward_right_expert": (disagree & (gate_toward_face == face_right)).sum(),
                     "moe_right_when_disagree": (disagree & is_correct(scores, "score_moe")).sum(),
                     "moe_errors": (~is_correct(scores, "score_moe")).sum(),
                     "perfect_gate_errors": (~face_right & ~background_right).sum()})
    return pd.DataFrame(rows)


def far_by_type_and_illumination(scores):
    """MoE FAR ("errors/total") for every attack type and illumination at threshold 0.5."""
    attacks = scores[scores["is_spoof"] == 1].copy()
    attacks["accepted"] = attacks["score_moe"] < THRESHOLD
    cells = attacks.groupby(["spoof_type", "illumination"])["accepted"].agg(["sum", "count"])
    cells["far"] = [f"{errors / total:.1%} ({errors:,}/{total:,})" for errors, total in zip(cells["sum"], cells["count"])]
    table = cells["far"].unstack(fill_value="")  # one row per attack type, one column per illumination
    table.index = table.index.map(data.SPOOF_TYPES)
    table.columns = table.columns.map(data.ILLUMINATION)
    return table.rename_axis(index="spoof_type", columns=None).reset_index()


def expert_agreement(scores):
    """Rows counted by which of the face expert, background expert and MoE are right at 0.5, for attacks and
    live faces separately, with the mean face gate weight of each group."""
    groups = pd.DataFrame({
        "class": np.where(scores["is_spoof"] == 1, "attack", "live"),
        "face_expert": np.where(is_correct(scores, "score_face"), "right", "wrong"),
        "background_expert": np.where(is_correct(scores, "score_background"), "right", "wrong"),
        "moe": np.where(is_correct(scores, "score_moe"), "right", "wrong"),
        "gate_face": scores["gate_face"],
    })
    table = groups.groupby(["class", "face_expert", "background_expert", "moe"])["gate_face"].agg(["count", "mean"])
    return table.rename(columns={"mean": "mean_gate_face"}).reset_index()


# ----------------------------------------------------------------------------- figures

def fig_far_frr_curve(scores, fig_dir):
    """FRR against FAR over all thresholds for every model, with its 0.5 and EER points."""
    fig, axis = plt.subplots(figsize=(3.5, 2.8), layout="constrained")
    for model, column in MODELS.items():
        frr, tpr, _ = roc_curve(scores["is_spoof"], scores[column])
        color = MODEL_COLORS[model]
        axis.plot(1 - tpr, frr, MODEL_STYLES[model], color=color, linewidth=1, label=model)
        predicted_spoof = scores[column] >= THRESHOLD
        far = (~predicted_spoof[scores["is_spoof"] == 1]).mean()
        frr_at_threshold = predicted_spoof[scores["is_spoof"] == 0].mean()
        axis.plot([far], [frr_at_threshold], "o", color=color, markersize=3)
        model_eer, _ = eer(scores["is_spoof"], scores[column])
        axis.plot([model_eer], [model_eer], "x", color=color, markersize=3)
    axis.plot([], [], "o", color="gray", markersize=3, label=f"threshold {THRESHOLD}")
    axis.plot([], [], "x", color="gray", markersize=3, label="EER")
    axis.set(xscale="log", yscale="log", xlim=(1e-4, 1), ylim=(1e-4, 1),
             xlabel="FAR (attacks accepted as live)", ylabel="FRR (live faces rejected)")
    axis.grid(True, which="major", linewidth=0.3, alpha=0.5)
    axis.legend(frameon=False, fontsize=5)
    save(fig, fig_dir, "cmp_far_frr_curve", "FRR against FAR over all thresholds (test)")


def fig_per_attack(per_attack_table, fig_dir):
    """Error rate per presentation type, baseline and MoE side by side."""
    types = list(dict.fromkeys(per_attack_table["spoof_type"]))
    positions = np.arange(len(types))
    bar_height = 0.4
    fig, axis = plt.subplots(figsize=(3.5, 3.2), layout="constrained")
    for offset, model in zip((-bar_height / 2, bar_height / 2), ("Baseline", "MoE")):
        table = per_attack_table[per_attack_table["model"] == model].set_index("spoof_type").loc[types]
        bars = axis.barh(positions + offset, table["error_rate"], height=bar_height * 0.9,
                         color=MODEL_COLORS[model], label=model)
        bar_labels = [f"{errors:,}/{total:,}" for errors, total in zip(table["errors"], table["total"])]
        axis.bar_label(bars, labels=bar_labels, padding=2, fontsize=5)
    axis.set_yticks(positions, [f"{name} (FRR)" if name == "Live" else name for name in types])
    axis.invert_yaxis()
    axis.margins(x=0.3)
    axis.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axis.set(xlabel="Error rate (FAR for attacks, FRR for live)", ylabel="Presentation type")
    axis.legend(frameon=False, fontsize=5, loc="lower right")
    save(fig, fig_dir, "cmp_per_attack", f"Test error rate per presentation type (threshold {THRESHOLD})")


def fig_gate(scores, fig_dir):
    """Distribution of the face-expert gate weight per presentation type."""
    types = sorted(scores["spoof_type"].unique())
    values = [scores.loc[scores["spoof_type"] == spoof_type, "gate_face"] for spoof_type in types]
    fig, axis = plt.subplots(figsize=(3.5, 2.8), layout="constrained")
    axis.boxplot(values, orientation="horizontal", showfliers=False, widths=0.6,
                 medianprops={"color": MODEL_COLORS["MoE"]})
    axis.set_yticks(range(1, len(types) + 1), [data.SPOOF_TYPES[spoof_type] for spoof_type in types])
    axis.invert_yaxis()
    axis.axvline(0.5, color="gray", linewidth=0.5, linestyle=":")
    axis.set(xlim=(0, 1), xlabel="Gate weight of the face expert (1 - background expert)", ylabel="Presentation type")
    save(fig, fig_dir, "cmp_gate", "MoE gate weight per presentation type (test)")


def fig_failures(scores, crop_dir, fig_dir, n_attack_types=5, n_live=3):
    """Face and background crops of the worst MoE false accept for each of the attack types with the most
    false accepts, then the worst false rejects."""
    table = failures(scores, n_per_kind=len(scores))
    false_accepts = table[table["kind"] == "false accept"]
    false_rejects = table[table["kind"] == "false reject"]
    top_types = false_accepts["spoof_type"].value_counts().index[:n_attack_types]
    examples = []
    for spoof_type in top_types:
        examples.append(false_accepts[false_accepts["spoof_type"] == spoof_type].head(1))  # worst first
    examples.append(false_rejects.head(n_live))
    examples = pd.concat(examples)
    if examples.empty:
        print("no MoE errors at threshold 0.5; skipping cmp_failures.png")
        return
    fig, axes = plt.subplots(2, len(examples), figsize=(7, 2.4), layout="constrained", squeeze=False)
    for column, row in enumerate(examples.to_dict("records")):
        for axis, kind in zip(axes[:, column], ("face", "background")):
            axis.imshow(data.load_image(None, row, kind, side=240, crop_dir=crop_dir))
            axis.set_xticks([])
            axis.set_yticks([])
        axes[0, column].set_title(f"{row['spoof_type']}\nP(spoof) {row['score_moe']:.3f}\ngate {row['gate_face']:.2f}",
                                  fontsize=5)
    for axis, name in zip(axes[:, 0], ["Face", "Background"]):
        axis.set_ylabel(name, fontsize=6)
    save(fig, fig_dir, "cmp_failures", "Worst MoE errors on test (attacks accepted, then live faces rejected)")


# ----------------------------------------------------------------------------- driver

def run_compare(baseline_dir="outputs/baseline", moe_dir="outputs/moe", out_dir="outputs/compare",
                crop_dir="data/processed/crops"):
    """Write the comparison and error-analysis tables and figures. Returns the tables as a dict of frames.
    The failure examples figure needs the checkpoint1.crops cache in crop_dir and is skipped without it."""
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    scores_by_split = {split: load_scores(baseline_dir, moe_dir, split) for split in ("val", "test")}
    test = scores_by_split["test"]

    tables = {"summary": summary(scores_by_split), "per_attack": per_attack(test), "per_condition": per_condition(test),
              "gate": gate_by_group(test), "attack_type_accuracy": attack_type_accuracy(test),
              "failures": failures(test), "far_type_illumination": far_by_type_and_illumination(test),
              "expert_agreement": expert_agreement(test), "routing": routing(scores_by_split)}
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)

    fig_far_frr_curve(test, fig_dir)
    fig_per_attack(tables["per_attack"], fig_dir)
    fig_gate(test, fig_dir)
    fig_far_frr(with_score(test, "score_moe"), fig_dir, "moe_far_frr", "MoE")
    if Path(crop_dir).exists():
        fig_failures(test, crop_dir, fig_dir)
    else:
        print(f"{crop_dir} not found; skipping cmp_failures.png")
    return tables


def main():
    parser = argparse.ArgumentParser(description="Compare the baseline and the Mixture of Experts.")
    parser.add_argument("--baseline-dir", default="outputs/baseline")
    parser.add_argument("--moe-dir", default="outputs/moe")
    parser.add_argument("--out-dir", default="outputs/compare")
    parser.add_argument("--crop-dir", default="data/processed/crops", help="checkpoint1.crops cache for the failure examples")
    args = parser.parse_args()

    tables = run_compare(args.baseline_dir, args.moe_dir, args.out_dir, args.crop_dir)
    summary_table = tables["summary"]
    print(summary_table[summary_table["split"] == "test"].to_string(index=False))
    print(tables["expert_agreement"].to_string(index=False))


if __name__ == "__main__":
    main()
