"""Calibrate where a gripped object appears in the wrist camera.

Runs one episode, renders the wrist camera every step in a window, and reports
the centroid/extent of a target color class so we can place a verification strip.
"""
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


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "marker_insertion"
    cam = int(sys.argv[2]) if len(sys.argv) > 2 else 1  # 1=wrist0(left), 2=wrist1(right)
    row = next(json.loads(l) for l in (ROOT / "benchmark" / "trials" / "dev.jsonl").read_text().splitlines()
               if json.loads(l)["task"] == task)
    scene = Scene(row)
    ctrl = make_policy()()
    ren = mj.Renderer(scene.m, height=240, width=320)
    reply = None
    rows = []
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
            if scene.steps % 10 == 0:
                ren.update_scene(scene.d, camera=("head", "wrist0", "wrist1")[cam])
                img = ren.render().astype(float)
                r, g, b = img[..., 0], img[..., 1], img[..., 2]
                # white marker body: bright and roughly neutral
                white = (r > 150) & (g > 150) & (b > 150)
                n = int(white.sum())
                if n > 30:
                    ys, xs = np.nonzero(white)
                    rows.append((scene.steps, n, round(float(xs.mean()), 1), round(float(ys.mean()), 1),
                                 int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())))
    ren.close()
    print(f"task={task} cam={cam} steps_with_white={len(rows)}")
    for r in rows:
        print("step=%d n=%d cx=%.1f cy=%.1f x[%d..%d] y[%d..%d]" % r)


if __name__ == "__main__":
    main()
