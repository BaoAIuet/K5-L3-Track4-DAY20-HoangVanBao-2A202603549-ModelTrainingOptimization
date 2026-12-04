"""Train and evaluate the Day 20 KitCheck experiments on CPU."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from kitcheck_data import CELL_BOXES, CLASSES, DATA_DIR, ROOT


TECHNIQUES = ("cosine", "rot90", "smooth")
SEEDS = (0, 1, 2)
EPOCHS = 24
BATCH = 48
SIZE = 40
LR = 0.003
WEIGHT_DECAY = 0.001
MIN_LR = 0.00015
SMOOTHING = 0.08
THREADS = 3
RUN_NAME = re.compile(rf"(base|{'|'.join(TECHNIQUES)})_s(\d+)")
KIT = (1, 2, 1, 2)  # empty, washer, nut, screw


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split(split: str):
    with (DATA_DIR / "manifest.csv").open(encoding="utf-8", newline="") as manifest:
        rows = [row for row in csv.DictReader(manifest) if row["split"] == split]
    if not rows:
        raise ValueError(f"No {split} images. Generate the split with tools/kitcheck_data.py.")

    images, labels, slots = [], [], []
    for row in rows:
        with Image.open(DATA_DIR / row["image"]) as board:
            board = board.convert("L")
            for slot, (left, top, right, bottom) in enumerate(CELL_BOXES, 1):
                crop = board.crop((left + 12, top + 12, right - 12, bottom - 12))
                pixels = np.asarray(crop.resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float32)
                images.append((pixels - np.median(pixels)) / 128.0)
                labels.append(CLASSES.index(row[f"slot{slot}"]))
                slots.append({"image": row["image"], "source": row["source"], "slot": slot})
    return torch.from_numpy(np.stack(images))[:, None], torch.tensor(labels), slots


def build_model() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 24, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(), nn.Linear(24 * 4 * 4, len(CLASSES)),
    )


def rotate_batch(images: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    turns = torch.randint(0, 4, (len(images),), generator=rng)
    rotated = images.clone()
    for k in (1, 2, 3):
        selected = turns == k
        rotated[selected] = torch.rot90(images[selected], k, dims=(2, 3))
    return rotated


@torch.inference_mode()
def predict(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    model.eval()
    return torch.cat([model(batch) for batch in images.split(BATCH)])


def scores(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    size = len(CLASSES)
    predicted = logits.argmax(dim=1)
    matrix = torch.bincount(labels * size + predicted, minlength=size**2).reshape(size, size)
    f1 = (2 * matrix.diag().double() / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)).tolist()
    correct = int(matrix.trace())
    return {
        "acc": correct / len(labels), "macro_f1": sum(f1) / size,
        "loss": float(F.cross_entropy(logits, labels)), "correct": correct,
        "n_slots": len(labels), "labels": list(CLASSES), "confusion": matrix.tolist(),
        "f1_by_class": dict(zip(CLASSES, f1, strict=True)),
    }


def detailed_scores(logits: torch.Tensor, labels: torch.Tensor, slots: list[dict], *, include_errors: bool):
    result = scores(logits, labels)
    confidence, predicted = logits.softmax(dim=1).max(dim=1)
    sources = {}
    for slot, actual, guess in zip(slots, labels.tolist(), predicted.tolist(), strict=True):
        group = sources.setdefault(slot["source"], {"correct": 0, "n_slots": 0})
        group["correct"] += actual == guess
        group["n_slots"] += 1
    result["by_source"] = sources

    # Slots for each board are contiguous and have the fixed order of CELL_BOXES.
    def kit_complete(batch: torch.Tensor) -> bool:
        return tuple(torch.bincount(batch, minlength=len(CLASSES)).tolist()) == KIT

    true_kits = [kit_complete(batch) for batch in labels.split(len(CELL_BOXES))]
    predicted_kits = [kit_complete(batch) for batch in predicted.split(len(CELL_BOXES))]
    result["kits"] = {
        "n_boards": len(true_kits), "complete": sum(true_kits),
        "false_approval": sum(guess and not actual for actual, guess in zip(true_kits, predicted_kits, strict=True)),
        "false_rejection": sum(actual and not guess for actual, guess in zip(true_kits, predicted_kits, strict=True)),
    }

    if include_errors:
        result["errors"] = [
            {**slots[i], "true": CLASSES[int(labels[i])], "pred": CLASSES[int(predicted[i])],
             "confidence": float(confidence[i])}
            for i in torch.where(labels != predicted)[0].tolist()
        ]
    return result


def val_rank(result: dict) -> tuple[float, float]:
    return result["acc"], result["macro_f1"]


def train(run: Path, train_data, val_data) -> None:
    config, seed_text = RUN_NAME.fullmatch(run.name).groups()
    seed = int(seed_text)
    run.mkdir(parents=True, exist_ok=False)
    weights = run / "weights" / "best.pt"
    weights.parent.mkdir()

    torch.manual_seed(seed)
    order_rng = torch.Generator().manual_seed(seed + 100)
    rotation_rng = torch.Generator().manual_seed(seed + 200)
    model = build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    schedule = None
    if config == "cosine":
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - 1, eta_min=MIN_LR)
    smoothing = SMOOTHING if config == "smooth" else 0.0
    x_train, y_train, _ = train_data
    x_val, y_val, val_slots = val_data
    history, best = [], None

    print(f"{run.name}: AdamW lr={LR}, {EPOCHS} epochs on CPU", flush=True)
    started = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        lr = optimizer.param_groups[0]["lr"]
        model.train()
        for indices in torch.randperm(len(x_train), generator=order_rng).split(BATCH):
            batch = x_train[indices]
            if config == "rot90":
                batch = rotate_batch(batch, rotation_rng)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(batch), y_train[indices], label_smoothing=smoothing).backward()
            optimizer.step()

        train_score = scores(predict(model, x_train), y_train)
        val_logits = predict(model, x_val)
        val_score = scores(val_logits, y_val)
        history.append({"epoch": epoch, "seconds": perf_counter() - started, "lr": lr,
                        "train_loss": train_score["loss"], "val_loss": val_score["loss"],
                        "train_acc": train_score["acc"], "val_acc": val_score["acc"],
                        "val_macro_f1": val_score["macro_f1"]})
        if best is None or val_rank(val_score) > val_rank(best):
            best = detailed_scores(val_logits, y_val, val_slots, include_errors=True)
            best["best_epoch"] = epoch
            torch.save(model.state_dict(), weights)
        if schedule is not None and epoch < EPOCHS:
            schedule.step()

    with (run / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    elapsed = perf_counter() - started
    write_json(run / "eval_val.json", {"run": run.name, "split": "val", **best})
    write_json(run / "run.json", {
        "args": {"seed": seed, "configuration": config, "device": "cpu", "threads": THREADS,
                 "epochs": EPOCHS, "batch": BATCH, "imgsz": SIZE, "optimizer": "AdamW",
                 "lr_initial": LR, "lr_final": history[-1]["lr"], "weight_decay": WEIGHT_DECAY,
                 "augmentation": "uniform quarter-turn" if config == "rot90" else "none",
                 "schedule": "cosine" if schedule is not None else "constant", "label_smoothing": smoothing},
        "n_parameters": sum(p.numel() for p in model.parameters()), "training_seconds": elapsed,
        "torch": str(torch.__version__), "numpy": np.__version__, "pillow": Image.__version__,
        "python": platform.python_version(), "system": platform.system(),
    })
    print(f"{run.name}: val acc={best['acc']:.4f}, macro-F1={best['macro_f1']:.4f}, "
          f"epoch={best['best_epoch']}, {elapsed:.1f} s", flush=True)


def choose_technique(runs: Path) -> str:
    return max(TECHNIQUES, key=lambda config: val_rank(read_json(runs / f"{config}_s0" / "eval_val.json")))


def lock(runs: Path) -> None:
    choice = runs / "selection.json"
    if choice.exists() or (runs / "TEST_LOG.txt").exists():
        raise ValueError("The final run is already locked. Use a new --runs-dir for a new experiment.")
    config = choose_technique(runs)
    for seed in SEEDS:
        for paired_config in ("base", config):
            read_json(runs / f"{paired_config}_s{seed}" / "eval_val.json")
    run = runs / f"{config}_s0"
    validation = run / "eval_val.json"
    write_json(choice, {
        "split": "val", "run": run.name, "checkpoint_epoch": read_json(validation)["best_epoch"],
        "strategy": "highest seed-0 val accuracy among three techniques; macro-F1 as tie breaker",
        "paired_seeds": list(SEEDS), "final_seed_rule": "fixed at seed 0",
        "decision_rule": "argmax", "weights_sha256": sha256(run / "weights" / "best.pt"),
        "validation_sha256": sha256(validation),
        "locked_at": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
    })
    print(f"Locked {run.name} using validation only.")


def test(runs: Path) -> None:
    selected = read_json(runs / "selection.json")
    run = runs / selected["run"]
    if (runs / "TEST_LOG.txt").exists() or (run / "eval_test.json").exists():
        raise ValueError("This experiment already started its final test. Use a separate --runs-dir for replay.")
    weights = run / "weights" / "best.pt"
    if (selected["split"] != "val" or sha256(weights) != selected["weights_sha256"]
            or sha256(run / "eval_val.json") != selected["validation_sha256"]):
        raise ValueError("The chosen checkpoint or validation evidence changed after locking.")

    model = build_model()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    x_test, y_test, slots = load_split("test")
    now = datetime.now(timezone(timedelta(hours=7)))
    with (runs / "TEST_LOG.txt").open("x", encoding="utf-8") as log:
        log.write(f"{now:%Y-%m-%d %H:%M:%S}  {run.name}\n")
    result = detailed_scores(predict(model, x_test), y_test, slots, include_errors=False)
    write_json(run / "eval_test.json", {"split": "test", "run": run.name, **result})
    print(f"{run.name}: test acc={result['acc']:.4f}, macro-F1={result['macro_f1']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    trainer.add_argument("runs", nargs="+", choices=[f"{c}_s{s}" for c in ("base", *TECHNIQUES) for s in SEEDS])
    commands.add_parser("confirm", help="Run two more paired seeds for baseline and the best seed-0 technique")
    commands.add_parser("lock", help="Save the final checkpoint choice using validation evidence")
    commands.add_parser("test", help="Evaluate the locked checkpoint once using the separate test split")
    args = parser.parse_args()

    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    runs = args.runs_dir
    try:
        if args.command in ("train", "confirm"):
            configs = args.runs if args.command == "train" else [
                f"{config}_s{seed}" for config in ("base", choose_technique(runs)) for seed in SEEDS[1:]
            ]
            train_data, val_data = load_split("train"), load_split("val")
            for name in configs:
                train(runs / name, train_data, val_data)
        elif args.command == "lock":
            lock(runs)
        else:
            test(runs)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
