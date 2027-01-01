"""Render head-camera snapshots at chosen sim steps for visual diagnosis."""
import json
import sys
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mujoco as mj
import numpy as np

from benchmark.scene import Scene
from benchmark.rust_bridge import make_policy

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    seed = int(sys.argv[1])
    steps = {int(s) for s in sys.argv[2:]} or {1800, 2100, 2400}
    row = next(json.loads(l) for l in (ROOT / "benchmark" / "trials" / "dev.jsonl").read_text().splitlines()
               if json.loads(l)["seed"] == seed)
    scene = Scene(row)
    ctrl = make_policy()()
    reply = None
    ren = mj.Renderer(scene.m, height=480, width=640)
    outdir = ROOT / "runs" / "snaps"
    outdir.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            req = ctrl.send(reply)
        except StopIteration:
            break
        if type(req) is int and req in (0, 1, 2):
            reply = scene.see(req)
        else:
            scene.step(req)
            reply = None
            if scene.steps in steps:
                ren.update_scene(scene.d, camera="head")
                img = ren.render()
                p = outdir / f"{seed}_{scene.steps}.png"
                from PIL import Image
                Image.fromarray(img).save(p)
                print("saved", p)
    ren.close()
    print(scene.score())
