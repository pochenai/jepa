"""Generate disjoint randomized dev, standard, and perturbed trial manifests."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

TASKS = {
    "jepa": list("JEPA"),
    "cube_turn": ["cube"],
    "marker_insertion": ["marker", "holder"],
    "airpods_insertion": ["case", "target"],
    "jepa_perturbation": list("JEPA"),
}


def generate(master: int, dev: int = 200, standard: int = 200, perturbed: int = 200) -> dict[str, list[dict]]:
    rng = random.Random(master)
    seeds: set[int] = set()
    layouts: set[str] = set()
    splits: dict[str, list[dict]] = {"dev": [], "standard": [], "perturbed": []}
    total = dev + standard + perturbed

    for task, names in TASKS.items():
        rows: list[dict] = []
        while len(rows) < total:
            seed = rng.getrandbits(63)
            if seed in seeds:
                continue
            trial = random.Random(seed)
            offsets = {name: [round(trial.uniform(-1.0, 1.0), 6) for _ in range(2)] for name in names}
            layout = json.dumps(offsets, sort_keys=True)
            if layout in layouts:
                continue
            layouts.add(layout)
            seeds.add(seed)
            row: dict = {"task": task, "seed": seed, "offsets": offsets}
            if task == "jepa_perturbation":
                name = trial.choice(names)
                while True:
                    dest = [round(trial.uniform(-1.0, 1.0), 6) for _ in range(2)]
                    if sum((a - b) ** 2 for a, b in zip(dest, offsets[name])) >= 0.25:
                        break
                row["perturbation"] = {"block": name, "new_offset": dest}
            rows.append(row)
        rng.shuffle(rows)
        for r in rows[:dev]:
            r["regime"] = "standard"
            splits["dev"].append(r)
        for r in rows[dev : dev + standard]:
            r["regime"] = "standard"
            splits["standard"].append(r)
        for r in rows[dev + standard :]:
            r["regime"] = "perturbed"
            splits["perturbed"].append(r)

    for rows in splits.values():
        rng.shuffle(rows)
    return splits


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate benchmark trial manifests.")
    parser.add_argument("--seed", type=int, default=2026123023897)
    parser.add_argument("--dev", type=int, default=200)
    parser.add_argument("--standard", type=int, default=200)
    parser.add_argument("--perturbed", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "trials")
    args = parser.parse_args()

    splits = generate(args.seed, dev=args.dev, standard=args.standard, perturbed=args.perturbed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "seed.txt").write_text(f"{args.seed}\n", encoding="utf-8")
    for name, rows in splits.items():
        (args.out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    print(
        f"Generated trials in {args.out}: "
        + ", ".join(f"{k}={len(v)}" for k, v in splits.items())
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
