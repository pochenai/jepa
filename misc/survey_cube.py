"""Survey cube_turn drift distribution over all dev episodes; optional trace of one seed."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from math import degrees
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent


def run_row(row):
    from benchmark.scene import Scene
    from benchmark.rust_bridge import make_policy
    import mujoco as mj
    scene = Scene(row)
    controller = make_policy()()
    reply = None
    trace = []
    try:
        while True:
            try:
                request = controller.send(reply)
            except StopIteration:
                break
            if type(request) is int and request in (0, 1, 2):
                reply = scene.see(request)
            else:
                scene.step(request)
                reply = None
                if TRACE and scene.steps % 40 == 0:
                    d = scene.d
                    trace.append((scene.steps, round(float(d.body("cube").xpos[2]) * 1000, 1),
                                  round(degrees(d.joint("turn").qpos[0]), 1),
                                  round(float(d.ctrl[6]) * 1000, 1), round(float(d.ctrl[13]) * 1000, 1)))
    except TimeoutError:
        pass
    mj.mj_forward(scene.m, scene.d)
    p0 = scene.poses["cube"][0]
    p1, _ = scene.pose("cube")
    res = scene.score()
    out = dict(seed=row["seed"], dx=round((p1 - p0).real, 2), dy=round((p1 - p0).imag, 2),
               drift=round(abs(p1 - p0), 2), ok=res["success"], bi=scene.bimanual,
               th=round(scene.turn_height, 1))
    if TRACE:
        out["trace"] = trace
    return out


TRACE = False

if __name__ == "__main__":
    rows = [json.loads(l) for l in (ROOT / "benchmark" / "trials" / "dev.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["task"] == "cube_turn"]
    if len(sys.argv) > 1 and sys.argv[1] == "trace":
        TRACE = True
        seed = int(sys.argv[2])
        row = next(r for r in rows if r["seed"] == seed)
        out = run_row(row)
        for t in out["trace"]:
            print(t)
        print({k: v for k, v in out.items() if k != "trace"})
    else:
        with ProcessPoolExecutor(max_workers=14) as pool:
            outs = list(pool.map(run_row, rows, chunksize=4))
        outs.sort(key=lambda o: -o["drift"])
        import statistics
        dys = [o["dy"] for o in outs]
        dxs = [o["dx"] for o in outs]
        print(f"n={len(outs)} ok={sum(o['ok'] for o in outs)}")
        print(f"dy mean={statistics.mean(dys):.2f} median={statistics.median(dys):.2f} min={min(dys)} max={max(dys)}")
        print(f"dx mean={statistics.mean(dxs):.2f} median={statistics.median(dxs):.2f} min={min(dxs)} max={max(dxs)}")
        print("worst 15 by drift:")
        for o in outs[:15]:
            print(o)
        print("bimanual=False:", [o for o in outs if not o["bi"]])
        json.dump(outs, open(ROOT / "runs" / "cube_drift_survey.json", "w"), indent=1)
