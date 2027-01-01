"""Record one head-camera video per task (and a concatenated five-tasks reel).

Renders a separate high-resolution view alongside the policy's own 240x320
sensor frames, so recording never perturbs the policy's inputs or physics.
Encoding uses the ffmpeg binary bundled with imageio-ffmpeg.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe, write_frames
from PIL import Image

from benchmark.rust_bridge import make_policy
from benchmark.scene import Scene

ROOT = Path(__file__).resolve().parent.parent
TASKS = ["jepa", "cube_turn", "marker_insertion", "airpods_insertion", "jepa_perturbation"]


def first_dev_row(task: str) -> dict:
    for line in (ROOT / "benchmark" / "trials" / "dev.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["task"] == task:
            return row
    raise KeyError(task)


def light(ren: mj.Renderer) -> None:
    world = ren.scene.lights[1]
    world.diffuse[:] = 0.045
    world.specular[:] = world.ambient[:] = 0
    key = ren.scene.lights[0]
    key.ambient[:] = 0.52
    key.diffuse[:] = 0.38
    key.specular[:] = 0


def record(row: dict, out: Path, width: int, height: int, every: int, fps: int) -> dict:
    scene = Scene(row)
    controller = make_policy()()
    ren = mj.Renderer(scene.m, height=height, width=width)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = write_frames(
        str(out), (width, height), fps=fps, codec="libx264", macro_block_size=1,
        pix_fmt_in="rgb24",
        output_params=["-threads", "2", "-preset", "fast", "-crf", "16", "-movflags", "+faststart"],
    )
    writer.send(None)
    last = None

    def grab() -> None:
        nonlocal last
        ren.update_scene(scene.d, camera="head")
        light(ren)
        img = ren.render()
        writer.send(img.tobytes())
        last = img

    reply = None
    grab()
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
                if scene.steps % every == 0:
                    grab()
    finally:
        writer.close()
        ren.close()
    if last is not None:
        Image.fromarray(last).save(out.with_suffix(".jpg"))
    return scene.score()


def concat(paths: list[Path], out: Path) -> None:
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in paths), encoding="utf-8")
    subprocess.run(
        [get_ffmpeg_exe(), "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-c", "copy", str(out)],
        check=True, capture_output=True,
    )
    listing.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "media")
    ap.add_argument("--task", choices=TASKS, default=None)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--every", type=int, default=10, help="capture every N sim steps (10 => 2x slow-motion at 25 fps)")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()

    tasks = [args.task] if args.task else TASKS
    made = []
    for task in tasks:
        row = first_dev_row(task)
        out = args.out / f"{task}.mp4"
        res = record(row, out, args.width, args.height, args.every, args.fps)
        print(f"{task}: success={res['success']} steps={res['steps']} -> {out}", flush=True)
        if not res["success"]:
            print(f"  WARNING: episode did not succeed: {res}", flush=True)
        made.append(out)
    if len(made) == len(TASKS):
        reel = args.out / "five-tasks.mp4"
        concat(made, reel)
        print(f"concatenated -> {reel}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
