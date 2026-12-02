"""Gated Mixture of Experts for CelebA-Spoof: a face expert and a background expert, fused by a learned gate.

    uv run python -m checkpoint1.moe [--manifest-dir data/processed] [--n-train N|all] [--n-val N|all]
        [--n-test N|all] [--epochs 3] [--seed 228] [--crop-dir DIR] [--recompute]

Both experts are ImageNet ResNet-18s. The face expert sees the face crop, the background expert the context
crop with the face filled with the mean colour (see checkpoint1.crops). The gate weights the two spoof logits per image.
Each expert is specialised by auxiliary heads on spoof images: the face expert predicts the attack type,
the background expert the illumination and environment. Training has two stages: the experts (and a first gate)
are trained on 90% of the training subjects, then the experts are frozen and the gate is trained on the other 10%,
whose faces the experts have not seen, with a target saying which expert was more right on each image.
Rows, threshold and caching follow checkpoint1.baseline, so the two models are scored on the same images.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from checkpoint1 import data
from checkpoint1.baseline import (DEFAULT_SIZES, IMAGENET_MEAN, IMAGENET_STD, SPLITS, default_workers, eer, metrics,
                                  parse_size, pick_device, set_seeds, subset, worker_context)

N_ATTACK_TYPES = 10  # Photo ... 3D Mask (labels 1-10 of spoof images)
N_ILLUMINATION = 4  # Normal, Strong, Back, Dark (labels 1-4 of spoof images)
N_ENVIRONMENT = 2  # Indoor, Outdoor (labels 1-2 of spoof images)
AUX_HEADS = {"face": {"attack_type": N_ATTACK_TYPES},
             "background": {"illumination": N_ILLUMINATION, "environment": N_ENVIRONMENT}}
IGNORE = -100  # aux target of live images: "Live" is the spoof label itself, and they have no illumination or environment
EXPERT_LOSS_WEIGHT = 0.5
AUX_LOSS_WEIGHT = 0.1
GATE_FRACTION = 0.10  # share of the training subjects held out to train the gate
GATE_EPOCHS = 3
GATE_LR = 1e-3


# ----------------------------------------------------------------------------- data

def aux_target(value):
    """Spoof labels 1..K become classes 0..K-1; live images (0) are ignored by the aux loss."""
    return value - 1 if value > 0 else IGNORE



class TwoCrops(Dataset):
    """(face crop, background crop, is_spoof, {aux head: class}), both crops 224x224."""

    def __init__(self, manifest, root, train, crop_dir=None):
        self.root = root
        self.crop_dir = crop_dir
        self.rows = data.compact_rows(manifest, data.CROP_COLUMNS + ["is_spoof", "spoof_type", "illumination",
                                                                     "environment"])
        if train:
            augment = [transforms.RandomHorizontalFlip(), transforms.RandomCrop(224)]
        else:
            augment = [transforms.CenterCrop(224)]
        self.transform = transforms.Compose(augment + [transforms.ToTensor(),
                                                       transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        face = data.load_image(self.root, row, "face", side=240, crop_dir=self.crop_dir)
        background = data.load_image(self.root, row, "background", side=240, crop_dir=self.crop_dir)
        aux_targets = {"attack_type": torch.tensor(aux_target(row["spoof_type"])),
                       "illumination": torch.tensor(aux_target(row["illumination"])),
                       "environment": torch.tensor(aux_target(row["environment"]))}
        return self.transform(face), self.transform(background), torch.tensor(float(row["is_spoof"])), aux_targets


def split_gate_subjects(train_set, fraction, seed):
    """(expert_set, gate_set): a seeded fraction of the training subjects goes to the gate set."""
    rng = np.random.default_rng(seed)
    subjects = sorted(train_set["subject"].unique())
    rng.shuffle(subjects)
    gate_subjects = set(subjects[:round(len(subjects) * fraction)])
    is_gate = train_set["subject"].isin(gate_subjects)
    return train_set[~is_gate].reset_index(drop=True), train_set[is_gate].reset_index(drop=True)


def make_loader(manifest, root, train, batch_size, workers, seed, crop_dir=None):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(TwoCrops(manifest, root, train, crop_dir), batch_size=batch_size, shuffle=train,
                      num_workers=workers, multiprocessing_context=worker_context(workers), generator=generator)


# ----------------------------------------------------------------------------- model

class Expert(nn.Module):
    """ImageNet ResNet-18 that returns its 512-d features, one spoof logit and the logits of its aux heads.
    aux_classes maps each aux head's name to its number of classes; the heads are what specialise the expert."""

    def __init__(self, aux_classes):
        super().__init__()
        self.backbone = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        n_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.spoof_head = nn.Linear(n_features, 1)
        self.aux_heads = nn.ModuleDict({name: nn.Linear(n_features, n_classes)
                                        for name, n_classes in aux_classes.items()})

    def forward(self, image):
        features = self.backbone(image)
        aux = {name: head(features) for name, head in self.aux_heads.items()}
        return features, self.spoof_head(features).squeeze(1), aux


class MoE(nn.Module):
    """Face and background experts whose spoof logits are mixed with softmax weights from a gate on both features."""

    def __init__(self):
        super().__init__()
        self.face_expert = Expert(AUX_HEADS["face"])
        self.background_expert = Expert(AUX_HEADS["background"])
        self.gate = nn.Sequential(nn.Linear(1024, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, face, background):
        face_features, face_logit, face_aux = self.face_expert(face)
        background_features, background_logit, background_aux = self.background_expert(background)
        gate_logits = self.gate(torch.cat([face_features, background_features], dim=1))
        gate = torch.softmax(gate_logits, dim=1)
        logit = gate[:, 0] * face_logit + gate[:, 1] * background_logit
        return {"logit": logit, "face_logit": face_logit, "background_logit": background_logit, "gate": gate,
                "gate_logits": gate_logits, "aux": face_aux | background_aux}


def aux_loss(logits, targets):
    """Cross entropy over the spoof images of the batch (0 if the batch has none)."""
    if (targets == IGNORE).all():
        return logits.sum() * 0  # cross_entropy would give NaN; this zero stays in the autograd graph
    return F.cross_entropy(logits, targets, ignore_index=IGNORE)


def moe_loss(outputs, targets, aux_targets, bce):
    """Fused BCE + weighted expert BCEs + weighted aux cross entropies of each expert. Returns (total, dict of the terms)."""
    terms = {"fused": bce(outputs["logit"], targets),
             "experts": bce(outputs["face_logit"], targets) + bce(outputs["background_logit"], targets)}
    for expert, heads in AUX_HEADS.items():
        terms[f"{expert}_aux"] = sum(aux_loss(outputs["aux"][name], aux_targets[name]) for name in heads)
    total = (terms["fused"] + EXPERT_LOSS_WEIGHT * terms["experts"]
             + AUX_LOSS_WEIGHT * (terms["face_aux"] + terms["background_aux"]))
    return total, terms


def gate_loss(outputs, targets, bce_per_image):
    """Fused BCE + cross entropy of the gate against the expert with the lower BCE on each image
    (0 = face, 1 = background). Returns (total, routing target)."""
    with torch.no_grad():
        expert_losses = torch.stack([bce_per_image(outputs["face_logit"], targets),
                                     bce_per_image(outputs["background_logit"], targets)], dim=1)
        better_expert = expert_losses.argmin(dim=1)
    fused = bce_per_image(outputs["logit"], targets).mean()
    return fused + F.cross_entropy(outputs["gate_logits"], better_expert), better_expert


@torch.no_grad()
def predict(model, manifest, root, device, batch_size, workers, seed, crop_dir=None):
    """Per row, in order: fused P(spoof), each expert's P(spoof), the face expert's gate weight and its
    predicted attack type (numbered as data.SPOOF_TYPES)."""
    model.eval()
    parts = []
    loader = make_loader(manifest, root, False, batch_size, workers, seed, crop_dir)
    for face, background, *_ in tqdm(loader, desc="predict", leave=False):
        outputs = model(face.to(device), background.to(device))
        parts.append(pd.DataFrame({
            "score": torch.sigmoid(outputs["logit"]).cpu().numpy(),
            "score_face": torch.sigmoid(outputs["face_logit"]).cpu().numpy(),
            "score_background": torch.sigmoid(outputs["background_logit"]).cpu().numpy(),
            "gate_face": outputs["gate"][:, 0].cpu().numpy(),
            "attack_type_pred": outputs["aux"]["attack_type"].argmax(dim=1).cpu().numpy() + 1,
        }))
    return pd.concat(parts, ignore_index=True)


def train(model, train_set, val_set, root, out_dir, config, device):
    """Train end to end with moe_loss. The epoch with the best validation AUC is saved to model.pt."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    n_spoof = train_set["is_spoof"].sum()
    n_live = len(train_set) - n_spoof
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(n_live / n_spoof), device=device))
    history = []
    best_auc = -1
    for epoch in range(config["epochs"]):
        model.train()
        totals = {"loss": 0, "fused": 0, "experts": 0, "face_aux": 0, "background_aux": 0}
        loader = make_loader(train_set, root, True, config["batch_size"], config["workers"], config["seed"] + epoch,
                             config["crop_dir"])
        for face, background, targets, aux_targets in tqdm(loader, desc=f"epoch {epoch + 1}/{config['epochs']}"):
            outputs = model(face.to(device), background.to(device))
            aux_targets = {name: target.to(device) for name, target in aux_targets.items()}
            loss, terms = moe_loss(outputs, targets.to(device), aux_targets, bce)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            totals["loss"] += loss.item() * len(targets)
            for name, value in terms.items():
                totals[name] += value.item() * len(targets)

        val_scores = predict(model, val_set, root, device, config["batch_size"], config["workers"], config["seed"],
                             config["crop_dir"])
        val_auc = roc_auc_score(val_set["is_spoof"], val_scores["score"])
        val_eer, _ = eer(val_set["is_spoof"], val_scores["score"])
        history.append({"epoch": epoch + 1, **{f"train_{name}": total / len(train_set) for name, total in totals.items()},
                        "val_auc": val_auc, "val_eer": val_eer, "val_gate_face": val_scores["gate_face"].mean()})
        print(history[-1])
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), out_dir / "model.pt")

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=device))


def train_gate(model, gate_set, val_set, root, out_dir, config, device):
    """Train only the gate on held-out subjects with gate_loss; the experts are frozen.
    The epoch with the best validation AUC is saved to model.pt."""
    for expert in (model.face_expert, model.background_expert):
        expert.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.gate.parameters(), lr=config["gate_lr"], weight_decay=config["weight_decay"])
    n_spoof = gate_set["is_spoof"].sum()
    n_live = len(gate_set) - n_spoof
    bce_per_image = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(n_live / n_spoof), device=device),
                                         reduction="none")
    history = []
    best_auc = -1
    for epoch in range(config["gate_epochs"]):
        model.eval()  # experts keep their BatchNorm statistics
        model.gate.train()
        total_loss = 0
        routed_right = 0
        loader = make_loader(gate_set, root, True, config["batch_size"], config["workers"], config["seed"] + 100 + epoch,
                             config["crop_dir"])
        for face, background, targets, _ in tqdm(loader, desc=f"gate epoch {epoch + 1}/{config['gate_epochs']}"):
            outputs = model(face.to(device), background.to(device))
            loss, better_expert = gate_loss(outputs, targets.to(device), bce_per_image)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(targets)
            routed_right += (outputs["gate_logits"].argmax(dim=1) == better_expert).sum().item()

        val_scores = predict(model, val_set, root, device, config["batch_size"], config["workers"], config["seed"],
                             config["crop_dir"])
        val_auc = roc_auc_score(val_set["is_spoof"], val_scores["score"])
        val_eer, _ = eer(val_set["is_spoof"], val_scores["score"])
        history.append({"epoch": epoch + 1, "train_gate_loss": total_loss / len(gate_set),
                        "train_routing_accuracy": routed_right / len(gate_set),
                        "val_auc": val_auc, "val_eer": val_eer, "val_gate_face": val_scores["gate_face"].mean()})
        print(history[-1])
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), out_dir / "model.pt")

    pd.DataFrame(history).to_csv(out_dir / "gate_history.csv", index=False)
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=device))


# ----------------------------------------------------------------------------- driver

def run_moe(root=None, manifest_dir="data/processed", out_dir="outputs/moe", sizes=None, seed=data.SEED, epochs=3,
            batch_size=64, lr=1e-4, weight_decay=1e-4, workers=None, recompute=False, crop_dir=None):
    """Train (or load the cached) MoE and score val and test. Returns (history, scores).
    With crop_dir, crops are read from the checkpoint1.crops cache instead of the full images."""
    root = data.check_data_root(root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seeds(seed)
    device = pick_device()
    if workers is None:
        workers = default_workers()

    sizes = sizes or {}
    splits = {}
    for split in SPLITS:
        manifest = pd.read_csv(Path(manifest_dir) / f"manifest_{split}.csv")
        splits[split] = subset(manifest, sizes.get(split, DEFAULT_SIZES[split]), seed)
    expert_set, gate_set = split_gate_subjects(splits["train"], GATE_FRACTION, seed)

    config = {"seed": seed, "epochs": epochs, "batch_size": batch_size, "lr": lr, "weight_decay": weight_decay,
              "expert_loss_weight": EXPERT_LOSS_WEIGHT, "aux_loss_weight": AUX_LOSS_WEIGHT, "aux_heads": AUX_HEADS,
              "gate_fraction": GATE_FRACTION, "gate_epochs": GATE_EPOCHS, "gate_lr": GATE_LR,
              "workers": workers,
              "manifest_dir": str(manifest_dir), "crop_dir": crop_dir, "background_fill": list(data.MASK_COLOR),
              "rows": {**{split: len(splits[split]) for split in SPLITS},
                       "expert_train": len(expert_set), "gate_train": len(gate_set)}}
    print(f"device {device}; rows {config['rows']}")

    config_path = out_dir / "config.json"
    score_paths = {split: out_dir / f"scores_{split}.csv" for split in ("val", "test")}
    cached = config_path.exists() and json.loads(config_path.read_text()) == config
    if cached and not recompute and all(path.exists() for path in score_paths.values()):
        print(f"reusing cached model and scores in {out_dir}")
        scores = {split: pd.read_csv(path) for split, path in score_paths.items()}
    else:
        config_path.write_text(json.dumps(config, indent=2))
        model = MoE().to(device)
        train(model, expert_set, splits["val"], root, out_dir, config, device)
        train_gate(model, gate_set, splits["val"], root, out_dir, config, device)
        scores = {}
        for split, path in score_paths.items():
            keep = ["path", "is_spoof", "spoof_type", "illumination", "environment"]
            predictions = predict(model, splits[split], root, device, batch_size, workers, seed, crop_dir)
            scores[split] = pd.concat([splits[split][keep].reset_index(drop=True), predictions], axis=1)
            scores[split].to_csv(path, index=False)

    history = pd.read_csv(out_dir / "history.csv")
    return history, scores


def main():
    parser = argparse.ArgumentParser(description="Gated face + background Mixture of Experts for CelebA-Spoof.")
    parser.add_argument("--data-root", default=None, help="CelebA_Spoof folder (default: $CELEBA_SPOOF_ROOT)")
    parser.add_argument("--manifest-dir", default="data/processed")
    parser.add_argument("--out-dir", default="outputs/moe")
    for split in SPLITS:
        parser.add_argument(f"--n-{split}", type=parse_size, default=DEFAULT_SIZES[split],
                            help=f"{split} images: N or 'all' (default {DEFAULT_SIZES[split]:,})")
    parser.add_argument("--seed", type=int, default=data.SEED)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=None, help="DataLoader workers (default: 0 if /dev/shm < 1 GB, else min(8, CPUs - 1))")
    parser.add_argument("--crop-dir", default=None, help="read crops from this checkpoint1.crops cache")
    parser.add_argument("--recompute", action="store_true", help="retrain even if the cached model matches")
    args = parser.parse_args()

    sizes = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    history, scores = run_moe(args.data_root, args.manifest_dir, args.out_dir, sizes, args.seed, args.epochs,
                              args.batch_size, args.lr, workers=args.workers, recompute=args.recompute,
                              crop_dir=args.crop_dir)
    print(history.to_string(index=False))
    print(pd.DataFrame([metrics(scores["test"])]).to_string(index=False))


if __name__ == "__main__":
    main()
