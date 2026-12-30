"""Evaluate the compiled pure-Rust RGB policy across standard and perturbed splits."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
_SCENE = None
_POLICY = None


def binom_lower(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson binomial lower bound."""
    if n <= 0 or k <= 0:
        return 0.0
    if k >= n:
        return alpha ** (1.0 / n)
    log_c = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    lo, hi = 0.0, k / n
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        log_t = log_c + k * math.log(mid) + (n - k) * math.log1p(-mid)
        if log_t < -745.0:
            lo = mid
            continue
        term = math.exp(log_t)
        prob = term
        odds = mid / (1.0 - mid)
        for i in range(k, n):
            term *= ((n - i) / (i + 1)) * odds
            prob += term
            if term <= 1e-16 * prob:
                break
        if prob < alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _canonical(obj: Any) -> Any:
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, float)):
        v = float(obj)
        return 0.0 if v == 0.0 else v
    if isinstance(obj, list):
        return [_canonical(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _canonical(v) for k, v in sorted(obj.items())}
    return obj


def _layout_key(row: dict[str, Any]) -> str:
    return json.dumps(_canonical(row["offsets"]), sort_keys=True, separators=(",", ":"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing trials file: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key in ("task", "seed", "offsets"):
                if key not in row:
                    raise ValueError(f"{path}:{lineno} missing key {key!r}")
            rows.append(row)
    return rows


def validate_splits(named_splits: dict[str, list[dict[str, Any]]]) -> None:
    all_seeds: set[Any] = set()
    all_layouts: set[str] = set()
    for name, rows in named_splits.items():
        for row in rows:
            seed = row["seed"]
            if seed in all_seeds:
                raise ValueError(f"Duplicate/overlapping seed {seed} in {name}")
            all_seeds.add(seed)
            layout = _layout_key(row)
            if layout in all_layouts:
                raise ValueError(f"Duplicate/overlapping initial layout in {name} (seed={seed})")
            all_layouts.add(layout)


def _sha256(path: Path) -> tuple[str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def _init_worker(lib_path_str: str | None) -> None:
    global _SCENE, _POLICY
    from . import rust_bridge, scene

    _SCENE = scene
    _POLICY = rust_bridge.make_policy(Path(lib_path_str) if lib_path_str else None)


def _run_episode(row: dict[str, Any]) -> dict[str, Any]:
    try:
        res = _SCENE.run(copy.deepcopy(row), _POLICY)
    except (ValueError, ArithmeticError, RuntimeError) as err:
        res = {"success": False, "error": str(err)}
    out = {"task": row["task"], "seed": row["seed"], "regime": row.get("regime", "standard")}
    out.update(res)
    return out


def _summarize(episodes: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    by_task: dict[str, list[bool]] = {}
    for ep in episodes:
        by_task.setdefault(ep["task"], []).append(bool(ep["success"]))

    def stats(flags: list[bool]) -> dict[str, Any]:
        n = len(flags)
        k = sum(flags)
        return {
            "successes": k,
            "n": n,
            "rate": (k / n) if n else 0.0,
            "ci95_lower": binom_lower(k, n, 0.05),
        }

    tasks_summary = {t: stats(by_task[t]) for t in sorted(by_task)}
    nt = max(1, len(tasks_summary))
    for s in tasks_summary.values():
        s["simultaneous_lb95"] = binom_lower(s["successes"], s["n"], 0.05 / nt)
    overall = stats([bool(ep["success"]) for ep in episodes])
    return tasks_summary, overall


def _print_summary(report: dict[str, Any], out_path: Path | None) -> None:
    tasks = report["tasks"]
    overall = report["overall"]
    print(
        f"split={report['split']}  episodes={overall['n']}  "
        f"rust_policy={report['rust_policy_bytes']}B  time={report['elapsed_s']:.2f}s"
    )
    width = max([len("overall"), *(len(t) for t in tasks)], default=7)
    print(f"{'task':<{width}}  {'pass':>10}  {'rate':>7}  {'lb95':>7}  {'sim_lb95':>8}")
    for name, s in tasks.items():
        frac = f"{s['successes']}/{s['n']}"
        print(
            f"{name:<{width}}  {frac:>10}  {s['rate'] * 100:6.2f}%  "
            f"{s['ci95_lower'] * 100:6.2f}%  {s['simultaneous_lb95'] * 100:7.2f}%"
        )
    print("-" * (width + 42))
    frac = f"{overall['successes']}/{overall['n']}"
    print(
        f"{'overall':<{width}}  {frac:>10}  {overall['rate'] * 100:6.2f}%  "
        f"{overall['ci95_lower'] * 100:6.2f}%"
    )
    if out_path is not None:
        print(f"wrote {out_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate pure-Rust JEPA policy.")
    parser.add_argument("--split", choices=("dev", "standard", "perturbed"), default="dev")
    parser.add_argument("--limit", type=int, default=None, help="Max episodes per task")
    parser.add_argument("--task", type=str, default=None, help="Filter to one task")
    parser.add_argument("--jobs", type=int, default=8, help="Parallel worker processes")
    parser.add_argument("--trials", type=Path, default=BENCH_DIR / "trials")
    parser.add_argument("--lib", type=Path, default=None, help="Path to libjepa_policy.so")
    parser.add_argument("--out", type=Path, default=None, help="Path to write JSON report")
    parser.add_argument("--require-99", action="store_true", help="Exit 1 if any task < 99%")
    args = parser.parse_args(argv)

    trials_dir = args.trials.resolve()
    splits_loaded = {
        name: load_jsonl(trials_dir / f"{name}.jsonl")
        for name in ("dev", "standard", "perturbed")
    }
    validate_splits(splits_loaded)
    split_rows = splits_loaded[args.split]

    selected: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for row in split_rows:
        t = row["task"]
        if args.task is not None and t != args.task:
            continue
        if args.limit is not None and counts[t] >= args.limit:
            continue
        counts[t] += 1
        selected.append(row)

    rust_src = REPO_ROOT / "src" / "lib.rs"
    rust_hash, rust_bytes = _sha256(rust_src)
    lib_path = (args.lib or (REPO_ROOT / "target" / "release" / "libjepa_policy.so")).resolve()
    lib_hash, lib_bytes = _sha256(lib_path)

    code_hashes: dict[str, str] = {
        "src/lib.rs": rust_hash,
        "Cargo.toml": _sha256(REPO_ROOT / "Cargo.toml")[0],
        "libjepa_policy.so": lib_hash,
    }
    for rel in ("glyphs.py", "rig.py", "scene.py", "generate.py", "rust_bridge.py", "evaluate.py"):
        code_hashes[f"benchmark/{rel}"] = _sha256(BENCH_DIR / rel)[0]

    input_hashes = {
        f"{name}.jsonl": _sha256(trials_dir / f"{name}.jsonl")[0]
        for name in ("dev", "standard", "perturbed")
    }
    if (trials_dir / "seed.txt").is_file():
        input_hashes["seed.txt"] = _sha256(trials_dir / "seed.txt")[0]

    t0 = time.monotonic()
    lib_str = str(lib_path)
    if not selected:
        episodes: list[dict[str, Any]] = []
    elif args.jobs == 1:
        _init_worker(lib_str)
        episodes = [_run_episode(r) for r in selected]
    else:
        workers = min(args.jobs, len(selected))
        chunksize = max(1, min(8, len(selected) // (workers * 3)))
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(lib_str,)
        ) as pool:
            episodes = []
            for ep in pool.map(_run_episode, selected, chunksize=chunksize):
                episodes.append(ep)
                if len(episodes) % 100 == 0 or len(episodes) == len(selected):
                    ok_so_far = sum(1 for e in episodes if e["success"])
                    print(
                        f"  [{args.split}] {len(episodes)}/{len(selected)} "
                        f"({ok_so_far}/{len(episodes)} = {100*ok_so_far/len(episodes):.1f}%)",
                        flush=True,
                    )
    elapsed_s = time.monotonic() - t0

    tasks_summary, overall = _summarize(episodes)
    report: dict[str, Any] = {
        "split": args.split,
        "task_filter": args.task,
        "limit_per_task": args.limit,
        "jobs": args.jobs,
        "elapsed_s": round(elapsed_s, 3),
        "rust_policy_bytes": rust_bytes,
        "compiled_lib_bytes": lib_bytes,
        "sha256": {"code": code_hashes, "inputs": input_hashes},
        "overall": overall,
        "tasks": tasks_summary,
        "episodes": episodes,
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    _print_summary(report, args.out)
    if args.require_99 and any(s["rate"] < 0.99 for s in tasks_summary.values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
