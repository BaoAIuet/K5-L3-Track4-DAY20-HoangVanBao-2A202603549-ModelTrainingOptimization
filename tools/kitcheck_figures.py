"""Render Day 20 KitCheck diagnostics and validation charts from saved runs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
DATA = ROOT / "data" / "kitcheck"
FIGURES = ROOT / "figures"
BG = "#f3f6fa"
INK = "#14233c"
MUTED = "#4e617b"
GRID = "#dce4ee"
TRAIN = "#2564bf"
VAL = "#087f73"
ALERT = "#b54131"


@lru_cache(maxsize=None)
def font(size: int, bold: bool = False):
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = (
        windows_fonts / ("segoeuib.ttf" if bold else "segoeui.ttf"),
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(str(candidate), size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def heading(width: int, height: int, title: str, subtitle: str):
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    draw.text((34, 24), title, font=font(32, True), fill=INK)
    draw.text((35, 68), subtitle, font=font(17), fill=MUTED)
    return image, draw


def save(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    print(f"Wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")


def card(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    draw.rounded_rectangle(box, radius=14, fill="white", outline=GRID)


def baseline_curves(baseline: Path) -> None:
    with (baseline / "results.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    epochs = [int(row["epoch"]) for row in rows]
    if not epochs:
        raise ValueError("Baseline results.csv does not contain any epochs")

    best_epoch = read_scores(baseline / "eval_val.json")["best_epoch"]
    image, draw = heading(1120, 730, "Baseline learning curves", f"KitCheck  /  base_s0  /  selected checkpoint at epoch {best_epoch}")
    panels = (
        ("Cross-entropy loss", (("Train", "train_loss", TRAIN), ("Validation", "val_loss", VAL)), "loss"),
        ("Cell accuracy", (("Train", "train_acc", TRAIN), ("Validation", "val_acc", VAL)), "percent"),
        ("Validation macro-F1", (("Validation", "val_macro_f1", VAL),), "percent"),
        ("Learning rate", (("Optimizer", "lr", TRAIN),), "lr"),
    )
    for index, (title, series, scale) in enumerate(panels):
        x = 34 + index % 2 * 534
        y = 106 + index // 2 * 300
        card(draw, (x, y, x + 518, y + 284))
        draw.text((x + 18, y + 14), title, font=font(20, True), fill=INK)
        left, right = x + 87, x + 493
        top, bottom = y + 62, y + 229

        lines = [(name, [float(row[column]) for row in rows], color) for name, column, color in series]
        peak = max(value for _, values, _ in lines for value in values)
        maximum = 1.0
        if scale == "loss":
            maximum = max(0.5, math.ceil(peak * 2) / 2)
        elif scale == "lr":
            maximum = max(1e-8, peak * 1.25)

        for tick in range(5):
            proportion = tick / 4
            value = maximum * proportion
            point_y = bottom - (bottom - top) * proportion
            draw.line((left, point_y, right, point_y), fill=GRID)
            tick_label = f"{value:.0%}" if scale == "percent" else f"{value:.3g}"
            draw.text((left - 8, point_y), tick_label, anchor="rm", font=font(13), fill=MUTED)

        span = max(1, epochs[-1] - epochs[0])
        best_x = left + (best_epoch - epochs[0]) * (right - left) / span
        for dash in range(top, bottom, 8):
            draw.line((best_x, dash, best_x, min(dash + 4, bottom)), fill=MUTED)
        for epoch in sorted({epochs[round((len(epochs) - 1) * tick / 4)] for tick in range(5)}):
            point_x = left + (epoch - epochs[0]) * (right - left) / span
            draw.text((point_x, bottom + 10), str(epoch), anchor="mt", font=font(13), fill=MUTED)

        for line_index, (name, values, color) in enumerate(lines):
            points = [
                (left + (right - left) * (epoch - epochs[0]) / span, bottom - (bottom - top) * value / maximum)
                for epoch, value in zip(epochs, values, strict=True)
            ]
            draw.line(points, fill=color, width=3, joint="curve")
            point_x, point_y = points[-1]
            draw.ellipse((point_x - 3, point_y - 3, point_x + 3, point_y + 3), fill=color)
            legend_x = x + 175 + line_index * 106
            draw.line((legend_x, y + 265, legend_x + 14, y + 265), fill=color, width=3)
            draw.text((legend_x + 20, y + 265), name, anchor="lm", font=font(13), fill=MUTED)

    save(image, baseline / "n20_curves.png")


def read_scores(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def select_errors(errors: list[dict]) -> list[dict]:
    remaining = sorted(errors, key=lambda entry: (-entry["confidence"], entry["image"], entry["slot"]))
    chosen = []
    sources = set()
    images = set()
    confusions = set()
    for _ in range(min(3, len(remaining))):
        selected = max(remaining, key=lambda entry: (
            (entry["true"], entry["pred"]) not in confusions,
            entry["source"] not in sources,
            entry["image"] not in images,
            entry["confidence"],
        ))
        chosen.append(selected)
        remaining.remove(selected)
        sources.add(selected["source"])
        images.add(selected["image"])
        confusions.add((selected["true"], selected["pred"]))
    return chosen


def validation_errors(baseline: Path, figures: Path) -> None:
    errors = select_errors(read_scores(baseline / "eval_val.json")["errors"])
    if not errors:
        print("base_s0 has no validation errors to render")
        return
    width = 68 + 340 * len(errors) - 14
    image, draw = heading(width, 520, "Validation errors", "KitCheck  /  base_s0  /  boxed slot enlarged below")
    for index, error in enumerate(errors):
        x = 34 + 340 * index
        card(draw, (x, 106, x + 326, 490))
        path = Path(error["image"])
        with Image.open(DATA / path) as original:
            board = original.convert("RGB")
        col = (error["slot"] - 1) % 3
        row = (error["slot"] - 1) // 3
        cell_width, cell_height = board.width // 3, board.height // 2
        box = (col * cell_width, row * cell_height, (col + 1) * cell_width, (row + 1) * cell_height)
        thumbnail = board.resize((237, 158), Image.Resampling.LANCZOS)
        scale_x = thumbnail.width / board.width
        scale_y = thumbnail.height / board.height
        drawn_box = tuple(round(value * scale + offset) for value, scale, offset in zip(
            box, (scale_x, scale_y, scale_x, scale_y), (x + 44, 169, x + 44, 169), strict=True,
        ))
        image.paste(thumbnail, (x + 44, 169))
        draw.rectangle(drawn_box, outline="white", width=6)
        draw.rectangle(drawn_box, outline=ALERT, width=3)

        source = error["source"]
        true, pred = error["true"], error["pred"]
        draw.text((x + 17, 119), source, font=font(20, True), fill=INK)
        draw.text((x + 17, 146), f"{path.name}  /  slot {error['slot']}", font=font(15), fill=MUTED)
        image.paste(board.crop(box).resize((128, 128), Image.Resampling.LANCZOS), (x + 17, 344))
        label_x = x + 161
        draw.text((label_x, 348), "True label", font=font(13), fill=MUTED)
        draw.text((label_x, 365), true, font=font(18, True), fill=INK)
        draw.text((label_x, 392), "Prediction", font=font(13), fill=MUTED)
        draw.text((label_x, 409), pred, font=font(18, True), fill=ALERT)
        draw.text((label_x, 442), f"Confidence {error['confidence']:.2%}", font=font(14), fill=MUTED)
        print(f"{path}: slot {error['slot']}, true={true}, prediction={pred}, confidence={error['confidence']:.4f}")
    save(image, figures / "val-errors.png")


def validation_comparison(runs_dir: Path) -> None:
    runs = []
    for path in runs_dir.glob("*/eval_val.json"):
        match = re.fullmatch(r"(.+)_s(\d+)", path.parent.name)
        if match:
            name, seed = match.groups()
            runs.append((int(seed), name, read_scores(path)))
    if not runs:
        raise FileNotFoundError(f"No KitCheck validation runs found under {runs_dir}")
    runs.sort(key=lambda item: (item[0], item[1] != "base", item[1]))

    height = 211 + 41 * len(runs)
    image, draw = heading(1120, height, "Validation by run", "KitCheck  /  same validation split for every configuration and seed")
    card(draw, (34, 106, 1086, height - 25))
    for left, metric, label, color in ((240, "acc", "Cell accuracy", TRAIN), (658, "macro_f1", "Macro-F1", VAL)):
        width = 318
        draw.text((left, 121), label, font=font(20, True), fill=INK)
        for tick in range(5):
            point_x = left + width * tick / 4
            draw.text((point_x, 156), f"{tick / 4:.0%}", anchor="mt", font=font(13), fill=MUTED)
            draw.line((point_x, 177, point_x, height - 38), fill=GRID)
        for index, (seed, name, scores) in enumerate(runs):
            y = 185 + 41 * index
            if metric == "acc":
                draw.text((54, y + 10), f"{name}_s{seed}", anchor="lm", font=font(16, name == "base"), fill=INK)
            value = scores[metric]
            draw.rectangle((left, y, left + width * value, y + 20), fill=color)
            draw.text((left + width + 12, y + 10), f"{value:.2%}", anchor="lm", font=font(15), fill=INK)
    save(image, runs_dir / "val_bars.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose", action="store_true", help="render baseline curves and validation mistakes")
    parser.add_argument("--compare", action="store_true", help="render validation metrics across runs")
    parser.add_argument("--runs-dir", type=Path, default=RUNS, help="directory containing the run folders")
    parser.add_argument("--figures-dir", type=Path, default=FIGURES, help="output directory for the validation mistakes")
    args = parser.parse_args()
    if args.diagnose or not args.compare:
        baseline = args.runs_dir / "base_s0"
        baseline_curves(baseline)
        validation_errors(baseline, args.figures_dir)
    if args.compare or not args.diagnose:
        validation_comparison(args.runs_dir)


if __name__ == "__main__":
    main()
