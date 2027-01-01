"""Run specific failing seeds and dump full success-criterion details."""
import json
import sys
from math import degrees
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from benchmark.scene import Scene
from benchmark.rust_bridge import make_policy

ROOT = Path(__file__).resolve().parent.parent


def run_debug(row):
    scene = Scene(row)
    controller = make_policy()()
    reply = None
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
    except TimeoutError:
        print("TIMEOUT")
    return scene


def diag(row):
    scene = run_debug(row)
    d = scene.d
    import mujoco as mj
    mj.mj_forward(scene.m, d)
    res = scene.score()
    print(f"== {row['task']} seed={row['seed']} success={res['success']}")
    if "cube" in scene.poses:
        p0 = scene.poses["cube"][0]
        p1, a1 = scene.pose("cube")
        drift = abs(p1 - p0)
        up = float(d.body("cube").xmat[8])
        turn = degrees(d.joint("turn").qpos[0])
        z = float(d.body("cube").xpos[2]) * 1000
        print(f"  init=({p0.real:.1f},{p0.imag:.1f}) final=({p1.real:.1f},{p1.imag:.1f}) drift={drift:.2f}mm (need<10)")
        print(f"  up={up:.4f} (need>0.99) turn={turn:.2f} (need 85-95) z={z:.2f} (need 26.5-30.5)")
        print(f"  bimanual={scene.bimanual} turn_height={scene.turn_height:.1f} lift={scene.lift['cube']:.1f}")
        print(f"  stable={res['stable']} clear={res['clear']} steps={res['steps']}")
    elif "cup" in scene.poses:
        cup_p, cup_a = scene.pose("cup")
        print(f"  cup=({cup_p.real:.1f},{cup_p.imag:.1f}) up={float(d.body('cup').xmat[8]):.4f}")
        for n in ("black", "red"):
            rel = (scene.pose(n)[0] - cup_p) * np.exp(-1j * cup_a)
            z = float(d.body(n).xpos[2]) * 1000
            m7 = float(d.body(n).xmat[7])
            m8 = float(d.body(n).xmat[8])
            print(f"  {n}: rel=({rel.real:.2f},{rel.imag:.2f}) |rel|={abs(rel):.2f} (need<26) z={z:.2f} (need 64-74)")
            print(f"    xmat7={m7:.4f} (need>0.96) xmat8={m8:.4f} lift={scene.lift[n]:.1f} (need>155)")
        print(f"  stable={res['stable']} clear={res['clear']} steps={res['steps']}")
    else:
        print(" ", {k: v for k, v in res.items() if k != "success"})
    return res


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]]
    rows = {}
    for name in ("dev", "standard", "perturbed"):
        for line in (ROOT / "benchmark" / "trials" / f"{name}.jsonl").read_text().splitlines():
            r = json.loads(line)
            rows[r["seed"]] = r
    for s in seeds:
        diag(rows[s])
