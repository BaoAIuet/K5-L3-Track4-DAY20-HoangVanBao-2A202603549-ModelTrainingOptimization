"""Is B really better than A? Paired comparison over seeds.

    python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*"
    python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50

Runs are paired by their seed suffix (_s0, _s1, ...), so each seed of A meets the same seed of B: the same
data order and the same initial head, so the difference is mostly the technique, not the luck of the draw.
Reports per-seed differences, their mean and an exact sign-flip permutation p-value.
With 2–4 pairs, it shows their min–max spread. With at least 5 pairs, it reports a 95% bootstrap CI.

Read it honestly: with n seeds the smallest possible p is 2 / 2**n (n=3 -> 0.25!). Three seeds can show the
direction and the spread; they cannot "prove" a small gain. p > 0.05 never means "the same".
"""
from __future__ import annotations

import argparse
import glob
import itertools
import re
from pathlib import Path

import numpy as np

from common import RUNS, read_json, write_json


def get(d: dict, path: str):
    for k in path.split("."):
        d = d[k]
    return float(d)


def collect(pattern: str, metric: str, split: str) -> dict[int, float]:
    out = {}
    for r in sorted(glob.glob(pattern)):
        m = re.search(r"_s(\d+)$", Path(r).name)
        f = Path(r) / f"eval_{split}.json"
        if m and f.exists():
            out[int(m.group(1))] = get(read_json(f), metric)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help='baseline runs, glob, e.g. "runs/base_s*"')
    ap.add_argument("--b", required=True, help='technique runs, glob, e.g. "runs/wsd_s*"')
    ap.add_argument("--metric", default="map50_95", help="key path inside eval_<split>.json, e.g. map50 or acc")
    ap.add_argument("--split", default="val", choices=["val"])
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out-dir", type=Path, default=RUNS, help="directory for the comparison JSON")
    a = ap.parse_args()

    try:
        A, B = collect(a.a, a.metric, a.split), collect(a.b, a.metric, a.split)
    except (KeyError, TypeError, ValueError) as exc:
        ap.error(f"Không đọc được metric {a.metric!r} từ eval_val.json: {exc}")
    seeds = sorted(set(A) & set(B))
    if len(seeds) < 2:
        ap.error(f"Có {len(seeds)} seed ghép cặp, cần ít nhất 2. Đặt tên run như base_s0, wsd_s0 và đo val cho cả hai cấu hình.")
    d = np.array([B[s] - A[s] for s in seeds])
    flips = np.array(list(itertools.product([1, -1], repeat=len(d))))
    null = np.abs((flips * d).mean(1))
    p = float((null >= abs(d.mean()) - 1e-12).mean())
    print(f"metric: {a.metric} ({a.split})   pairs: {len(d)} seeds {seeds}")
    for s in seeds:
        print(f"  seed {s}:  A {A[s]:.4f}  B {B[s]:.4f}  B-A {B[s] - A[s]:+.4f}")
    if len(d) < 5:  # a percentile bootstrap of <5 values is just their spread, not a 95% CI
        lo, hi = float(d.min()), float(d.max())
        span = f"[min, max] of {len(d)} paired differences [{lo:+.4f}, {hi:+.4f}] (too few seeds for a CI)"
    else:
        if a.boot < 1:
            ap.error("--boot phải là số nguyên dương.")
        rng = np.random.default_rng(20261203)
        boot = rng.choice(d, size=(a.boot, len(d)), replace=True).mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        span = f"95% bootstrap CI [{lo:+.4f}, {hi:+.4f}]"
    print(f"mean B-A {d.mean():+.4f}   {span}   sign-flip p = {p:.3f} "
          f"(smallest possible with n={len(d)}: {2 / 2 ** len(d):.3f})")
    if lo > 0:
        verdict = ("B better on every seed pair (few seeds: not proof; add seeds, then test once)" if len(d) < 5 else "B better on every resample of these seeds (val only)")
    elif hi < 0:
        verdict = "B worse"
    else:
        verdict = "not enough evidence either way: the interval crosses 0 (this is NOT 'the same')"
    print("verdict:", verdict)
    left = Path(a.a).name.rstrip("*").removesuffix("_s")
    right = Path(a.b).name.rstrip("*").removesuffix("_s")
    metric = re.sub(r"[^\w.-]+", "_", a.metric)
    name = f"compare_{left}_vs_{right}_{a.split}_{metric}.json"
    bounds = [round(float(lo), 5), round(float(hi), 5)]
    write_json({"metric": a.metric, "split": a.split, "seeds": seeds, "a": [A[s] for s in seeds],
                "b": [B[s] for s in seeds], "diff": d.round(5).tolist(), "mean": round(float(d.mean()), 5),
                "min_max": bounds if len(d) < 5 else None, "ci95": bounds if len(d) >= 5 else None,
                "p_signflip": p, "verdict": verdict}, a.out_dir / name)



if __name__ == "__main__":
    main()
