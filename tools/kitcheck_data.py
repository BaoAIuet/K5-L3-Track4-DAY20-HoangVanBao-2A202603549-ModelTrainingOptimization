"""Render labeled views of six-compartment hardware trays for Day 20.

The renderer is adapted from Hoang Van Bao's Day 18 KitCheck src/dataset.py
at c2ffd59c322e78289733876f3f4c3a9a8cbadbae. The synthetic images and labels
are available under CC0-1.0, as documented in the Day 18 report.

    python tools/kitcheck_data.py --splits train val
    python tools/kitcheck_data.py --splits test  # after runs/selection.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "kitcheck"
SELECTION = ROOT / "runs" / "selection.json"
CLASSES = ("empty", "washer", "nut", "screw")
CELL_SIZE = 128
IMAGE_SIZE = (384, 256)
CELL_BOXES = tuple(
    (x, y, x + CELL_SIZE, y + CELL_SIZE)
    for y in range(0, IMAGE_SIZE[1], CELL_SIZE)
    for x in range(0, IMAGE_SIZE[0], CELL_SIZE)
)
SEED = 202620
SPLITS = ("train", "val", "test")
FIELDS = ("split", "source", "image", *(f"slot{i}" for i in range(1, 7)))


@dataclass(frozen=True)
class Setup:
    """One tray, lighting, and assortment configuration."""

    name: str
    split: str
    tray: tuple[int, int, int]
    metal: tuple[int, int, int]
    light: tuple[int, int]
    rotation: int
    finish: str
    nut: str = "hex"
    washer: str = "plain"
    part_scale: float = 1.0
    wear: int = 3


SETUPS = (
    Setup("graphite-mat", "train", (47, 55, 61), (160, 168, 171), (-1, -1), 0, "matte"),
    Setup("zinc-bench", "train", (106, 107, 101), (191, 188, 169), (1, -1), 90, "grain"),
    Setup("blue-polymer", "train", (43, 77, 105), (172, 176, 185), (-1, 1), 35, "smooth"),
    Setup("warm-fiber", "train", (136, 108, 81), (173, 160, 134), (1, 1), 125, "grain", washer="split"),
    Setup("stone-foam", "train", (173, 177, 169), (93, 103, 115), (-1, -1), 65, "matte", part_scale=0.89),
    Setup("plum-rubber", "train", (66, 48, 69), (205, 176, 142), (0, -1), 150, "matte", nut="flange"),
    Setup("green-plastic", "train", (53, 93, 81), (127, 137, 148), (-1, 0), 110, "smooth", part_scale=1.1),
    Setup("gray-board", "train", (126, 129, 144), (72, 78, 86), (1, -1), 15, "grain", nut="square"),
    Setup("sand-foam", "val", (168, 148, 115), (103, 112, 115), (-1, 1), 30, "matte", part_scale=0.93),
    Setup("navy-polymer", "val", (32, 52, 79), (184, 183, 172), (1, -1), 120, "smooth", nut="flange"),
    Setup("steel-jig", "val", (115, 124, 134), (154, 156, 149), (-1, -1), 70, "grain", washer="star", wear=6),
    Setup("cobalt-laminate", "test", (40, 68, 119), (168, 175, 183), (0, 1), 105, "smooth", washer="split", part_scale=0.9),
    Setup("ivory-composite", "test", (170, 157, 137), (132, 130, 119), (1, 0), 40, "grain", nut="flange", wear=7),
    Setup("bronze-rubber", "test", (90, 71, 64), (162, 146, 131), (-1, -1), 155, "matte", washer="star", part_scale=1.05, wear=5),
)

# Each source contains known complete kits and assorted shortages and surpluses.
BOARD_RECIPES = (
    ("screw", "screw", "washer", "washer", "nut", "empty"),
    ("screw", "washer", "washer", "nut", "empty", "empty"),
    ("screw", "screw", "washer", "nut", "nut", "empty"),
    ("screw", "screw", "washer", "washer", "nut", "nut"),
    ("screw", "screw", "washer", "washer", "empty", "empty"),
    ("screw", "screw", "washer", "washer", "nut", "empty"),
    ("screw", "washer", "nut", "nut", "empty", "empty"),
    ("screw", "washer", "washer", "washer", "nut", "empty"),
    ("screw", "screw", "screw", "washer", "nut", "empty"),
    ("washer", "nut", "nut", "empty", "empty", "empty"),
)


def tone(color: tuple[int, int, int], offset: int) -> tuple[int, int, int]:
    return tuple(max(0, min(255, channel + offset)) for channel in color)


def render_tray(setup: Setup, rng: random.Random, noise_rng: np.random.Generator) -> Image.Image:
    tray = Image.new("RGB", IMAGE_SIZE, tone(setup.tray, 14))
    draw = ImageDraw.Draw(tray)
    for left, top, right, bottom in CELL_BOXES:
        draw.rounded_rectangle((left + 5, top + 5, right - 6, bottom - 6), 10,
                               fill=tone(setup.tray, 8), outline=tone(setup.tray, -16), width=2)
        draw.rounded_rectangle((left + 8, top + 8, right - 9, bottom - 9), 8,
                               fill=setup.tray, outline=tone(setup.tray, -8))
        draw.line((left + 19, bottom - 10, right - 20, bottom - 10), fill=tone(setup.tray, 11))
        draw.line((right - 10, top + 20, right - 10, bottom - 20), fill=tone(setup.tray, 7))
        for _ in range(setup.wear):
            x = rng.randint(left + 15, right - 18)
            y = rng.randint(top + 15, bottom - 17)
            if setup.finish == "smooth" and rng.random() < 0.3:
                size = rng.randint(5, 14)
                draw.arc((x - size, y - size, x + size, y + size), 10, rng.randint(75, 330),
                         fill=tone(setup.tray, rng.choice((-12, 14))), width=1)
            else:
                dx, dy = rng.randint(-4, 6), rng.randint(-2, 8)
                draw.line((x, y, x + dx, y + dy), fill=tone(setup.tray, rng.choice((-11, 12))), width=1)

    width, height = IMAGE_SIZE
    yy, xx = np.mgrid[-1:1:complex(height), -1:1:complex(width)]
    light_x, light_y = setup.light
    coarse = np.asarray(Image.fromarray(noise_rng.integers(0, 256, (8, 12), dtype=np.uint8)).resize(
        IMAGE_SIZE, Image.Resampling.BICUBIC), dtype=np.float32)
    grain = noise_rng.normal(0, {"matte": 2.0, "grain": 2.4, "smooth": 1.0}[setup.finish], (height, width))
    if setup.finish == "grain":
        grain += 1.7 * np.sin(52 * yy + 2.0 * xx) + 0.9 * np.sin(105 * yy - 6 * xx)
    exposed = (coarse - 128) * 0.033 + grain + 9 * (light_x * xx + light_y * yy) - 6 * (xx * xx + yy * yy)
    return Image.fromarray(np.clip(np.asarray(tray) + exposed[..., None], 0, 255).astype(np.uint8))


DETAIL_SCALE = 3
PART_SIZE = 100


def bounds(x: float, y: float, radius: float) -> tuple[int, int, int, int]:
    return tuple(round(value * DETAIL_SCALE) for value in (x - radius, y - radius, x + radius, y + radius))


def polygon(x: float, y: float, radius: float, sides: int, angles: float = 0) -> list[tuple[int, int]]:
    return [
        (round(DETAIL_SCALE * (x + radius * math.cos(angle))),
         round(DETAIL_SCALE * (y + radius * math.sin(angle))))
        for index in range(sides)
        for angle in (angles + index * (2 * math.pi / sides),)
    ]


def ring_hole(draw: ImageDraw.ImageDraw, center: int, radius: int, metal: tuple[int, int, int]) -> None:
    draw.ellipse(bounds(center, center + 0.8, radius + 2.3), fill=tone(metal, -64))
    draw.ellipse(bounds(center, center + 1.2, radius + 0.7), fill=tone(metal, 23))
    draw.ellipse(bounds(center, center, radius - 0.2), fill=(0, 0, 0, 0))


def render_washer(draw: ImageDraw.ImageDraw, center: int, metal: tuple[int, int, int],
                  kind: str, rng: random.Random) -> None:
    radius = rng.randint(18, 25)
    hole = radius * rng.uniform(0.46, 0.62)
    if kind == "star":
        points = []
        for index in range(36):
            angle = index * math.pi / 18
            tooth = radius if index % 3 else radius * 0.83
            points.append((round((center + tooth * math.cos(angle)) * DETAIL_SCALE),
                           round((center + tooth * math.sin(angle)) * DETAIL_SCALE)))
        draw.polygon(points, fill=tone(metal, -40))
        draw.ellipse(bounds(center, center - 0.6, radius * 0.89), fill=metal)
    else:
        draw.ellipse(bounds(center, center + 1, radius), fill=tone(metal, -52))
        draw.ellipse(bounds(center, center - 0.5, radius - 1), fill=metal)
        draw.arc(bounds(center, center - 0.5, radius - 1.4), 194, 310,
                 fill=tone(metal, 49), width=DETAIL_SCALE)
        draw.arc(bounds(center, center, radius - 3), 17, 153, fill=tone(metal, -22), width=DETAIL_SCALE)
    ring_hole(draw, center, round(hole), metal)
    if kind == "split":
        cut = [(center + hole - 1, center), (center + radius + 2, center - 2),
               (center + radius + 2, center + 1), (center + hole - 1, center + 1.6)]
        draw.polygon([(round(x * DETAIL_SCALE), round(y * DETAIL_SCALE)) for x, y in cut], fill=(0, 0, 0, 0))


def render_nut(draw: ImageDraw.ImageDraw, center: int, metal: tuple[int, int, int],
               kind: str, rng: random.Random) -> None:
    radius = rng.randint(18, 25)
    sides = 4 if kind == "square" else 6
    outer = polygon(center, center, radius, sides)
    shoulder = polygon(center, center - 1.4, radius * 0.84, sides)
    if kind == "flange":
        draw.ellipse(bounds(center, center + 1, radius * 1.13), fill=tone(metal, -36))
        draw.arc(bounds(center, center, radius * 1.1), 181, 318, fill=tone(metal, 34), width=DETAIL_SCALE)
    facets = (22, -10, -38, -48, 5, 39) if sides == 6 else (5, -38, -13, 43)
    draw.polygon(outer, fill=tone(metal, -63))
    for index, shade in enumerate(facets):
        following = (index + 1) % sides
        draw.polygon((outer[index], outer[following], shoulder[following], shoulder[index]),
                     fill=tone(metal, shade))
    draw.polygon(shoulder, fill=metal)
    hole = round(radius * rng.uniform(0.39, 0.52))
    ring_hole(draw, center, hole, metal)
    draw.arc(bounds(center, center, hole + 1.6), 33, 161, fill=tone(metal, -34), width=DETAIL_SCALE)


def render_screw(draw: ImageDraw.ImageDraw, center: int, metal: tuple[int, int, int],
                 rng: random.Random) -> None:
    length = rng.randint(49, 79)
    start, end = (PART_SIZE - length) / 2, (PART_SIZE + length) / 2
    head, shaft, pitch = rng.randint(14, 21), rng.randint(5, 8), rng.randint(4, 7)

    def points(*pairs: tuple[float, float]) -> list[tuple[int, int]]:
        return [(round(x * DETAIL_SCALE), round((center + y) * DETAIL_SCALE)) for x, y in pairs]

    draw.polygon(points((start + 7, -shaft), (end - 6, -shaft), (end, -1), (end - 3, 3),
                        (end - 8, shaft), (start + 7, shaft)), fill=tone(metal, -33))
    draw.line(points((start + 8, -3), (end - 6, -3)), fill=tone(metal, 29), width=DETAIL_SCALE)
    for x in range(round(start) + 14, round(end) - 5, pitch):
        draw.line(points((x, -shaft), (x + 2.7, shaft - 0.2)), fill=tone(metal, 51), width=DETAIL_SCALE)
        draw.line(points((x + 1.5, -shaft), (x + 4, shaft + 0.6)), fill=tone(metal, -47), width=DETAIL_SCALE)
    draw.polygon(points((start, -head * 0.48), (start + 6, -head * 0.53), (start + 12, -shaft),
                        (start + 12, shaft), (start + 5, head * 0.53), (start, head * 0.42)), fill=tone(metal, -20))
    draw.ellipse([*points((start - 1, -head * 0.49))[0], *points((start + 6, head * 0.47))[0]],
                 fill=tone(metal, 14), outline=tone(metal, 38), width=DETAIL_SCALE)
    draw.line(points((start + 1.5, -3.5), (start + 3.8, 3.7)), fill=tone(metal, -67), width=DETAIL_SCALE)


def place_part(tray: Image.Image, box: tuple[int, int, int, int], label: str,
               setup: Setup, rng: random.Random) -> None:
    part = Image.new("RGBA", (PART_SIZE * DETAIL_SCALE,) * 2)
    draw = ImageDraw.Draw(part)
    center = PART_SIZE // 2
    metal = tone(setup.metal, rng.randint(-28, 33))
    if label == "washer":
        render_washer(draw, center, metal, setup.washer, rng)
    elif label == "nut":
        render_nut(draw, center, metal, setup.nut, rng)
    else:
        render_screw(draw, center, metal, rng)

    part = part.rotate(setup.rotation + rng.uniform(-105, 105), Image.Resampling.BICUBIC)
    side = round(PART_SIZE * setup.part_scale * rng.uniform(0.77, 1.13))
    part = part.resize((side, side), Image.Resampling.LANCZOS)
    left, top, right, bottom = box
    x = (left + right - side) // 2 + rng.randint(-13, 13)
    y = (top + bottom - side) // 2 + rng.randint(-13, 13)
    alpha = part.getchannel("A")
    shadow = alpha.point(lambda value: round(value * 0.45)).filter(ImageFilter.GaussianBlur(2.2))
    light_x, light_y = setup.light
    tray.paste(tone(setup.tray, -69), (x - 2 * light_x, y - 2 * light_y, x - 2 * light_x + side, y - 2 * light_y + side), shadow)
    tray.paste(part, (x, y), alpha)


def require_selection(selection_path: Path) -> None:
    if not selection_path.is_file():
        raise ValueError(f"Select the final run on validation before rendering test: {selection_path}")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    run = selection.get("run") if isinstance(selection, dict) else None
    if not isinstance(run, str) or not re.fullmatch(r"[\w-]+_s0", run) or selection.get("split") != "val":
        raise ValueError(f"{selection_path} must identify a seed-0 run selected on validation.")
    if not (selection_path.parent / run / "eval_val.json").is_file():
        raise ValueError(f"Missing validation result for the selected run: {run}.")


def audit_rows(rows: list[dict[str, str]]) -> None:
    source_splits = {}
    images = set()
    for row in rows:
        split, source = row["split"], row["source"]
        path = Path(row["image"])
        if split not in SPLITS or path.parts[:2] != (split, source) or len(path.parts) != 3:
            raise ValueError(f"Invalid dataset path for {split}/{source}: {path}")
        if source_splits.setdefault(source, split) != split:
            raise ValueError(f"A tray setup appears in more than one split: {source}")
        digest = hashlib.sha256((DATA_DIR / path).read_bytes()).digest()
        if digest in images:
            raise ValueError(f"Duplicate image: {path}")
        images.add(digest)


def generate(selected_splits: list[str], selection_path: Path = SELECTION) -> int:
    if "test" in selected_splits:
        if selected_splits != ["test"]:
            raise ValueError("Render test in a separate invocation after selecting on validation.")
        require_selection(selection_path)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest = DATA_DIR / "manifest.csv"
    rows = []
    if manifest.is_file():
        with manifest.open(encoding="utf-8", newline="") as existing:
            rows.extend(row for row in csv.DictReader(existing) if row["split"] not in selected_splits)
    if selected_splits == ["test"]:
        if {row["split"] for row in rows} != {"train", "val"}:
            raise ValueError("Render train and validation before rendering test.")
        audit_rows(rows)

    generated = 0
    for index, setup in enumerate(SETUPS):
        if setup.split not in selected_splits:
            continue
        folder = DATA_DIR / setup.split / setup.name
        folder.mkdir(parents=True, exist_ok=True)
        recipes = BOARD_RECIPES if setup.split == "train" else BOARD_RECIPES[:8]
        for number, recipe in enumerate(recipes, start=1):
            seed = SEED + 1000 * index + number
            rng = random.Random(seed)
            labels = list(recipe)
            rng.shuffle(labels)
            tray = render_tray(setup, rng, np.random.default_rng(seed))
            for box, label in zip(CELL_BOXES, labels, strict=True):
                if label != "empty":
                    place_part(tray, box, label, setup, rng)
            path = folder / f"board-{number:02d}.png"
            tray.save(path)
            rows.append(dict(zip(FIELDS, (setup.split, setup.name, path.relative_to(DATA_DIR).as_posix(), *labels), strict=True)))
            generated += 1

    rows.sort(key=lambda row: (SPLITS.index(row["split"]), row["source"], row["image"]))
    audit_rows(rows)
    with TemporaryDirectory(prefix="manifest-", dir=DATA_DIR) as staging:
        temp_manifest = Path(staging) / manifest.name
        with temp_manifest.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temp_manifest.replace(manifest)
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, required=True, help="Render train/val or a locked test split")
    parser.add_argument("--selection", type=Path, default=SELECTION, help="Validation selection JSON for test generation")
    args = parser.parse_args()
    try:
        count = generate(args.splits, args.selection)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Generated {count} board images. Manifest: {DATA_DIR / 'manifest.csv'}")


if __name__ == "__main__":
    main()
