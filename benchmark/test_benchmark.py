"""Audit, isolation playback, boundary, negative-control and statistical tests."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from .evaluate import binom_lower, load_jsonl, validate_splits
from .generate import generate
from .rust_bridge import DEFAULT_LIB, make_policy
from .scene import Scene, run

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
RUST_SRC = REPO_ROOT / "src" / "lib.rs"
CARGO_TOML = REPO_ROOT / "Cargo.toml"
TRIALS_DIR = BENCH_DIR / "trials"


def sample_examples() -> dict[str, dict]:
    first: dict[str, dict] = {}
    for row in load_jsonl(TRIALS_DIR / "dev.jsonl"):
        first.setdefault(row["task"], row)
    return first


PLAYBACK = """
import ctypes, hashlib, sys
import numpy as np
lib = ctypes.CDLL("./libjepa_policy.so")
lib.policy_new.restype = ctypes.c_void_p
lib.policy_free.argtypes = [ctypes.c_void_p]
lib.policy_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double)]
lib.policy_step.restype = ctypes.c_int32
ptr = lib.policy_new()
out = np.empty(14, dtype=np.float64)
out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
null_rgb = ctypes.POINTER(ctypes.c_uint8)()
rgb_ptr = null_rgb
keep = None
digest = hashlib.sha256()
try:
    while True:
        code = lib.policy_step(ptr, rgb_ptr, out_ptr)
        if code in (0, 1, 2):
            digest.update(bytes([code]))
            raw = sys.stdin.buffer.read(240 * 320 * 3)
            assert len(raw) == 240 * 320 * 3
            keep = np.frombuffer(raw, dtype=np.uint8).copy()
            rgb_ptr = keep.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        elif code == 3:
            digest.update(out.tobytes())
            rgb_ptr = null_rgb
            keep = None
        elif code == 4:
            break
        else:
            raise RuntimeError(f"bad status {code}")
finally:
    lib.policy_free(ptr)
assert not sys.stdin.buffer.read(1)
print(digest.hexdigest())
"""


class RustJepaBenchmarkTests(unittest.TestCase):
    def test_rust_source_audit(self):
        src = RUST_SRC.read_text(encoding="utf-8")
        raw = RUST_SRC.read_bytes()
        # Code size is no longer constrained (structured, readable implementation
        # is preferred over golfing); keep only a loose sanity bound against bloat.
        self.assertLess(len(raw), 200_000, f"src/lib.rs unexpectedly large: {len(raw)}")
        cargo = CARGO_TOML.read_text(encoding="utf-8")
        # Ensure zero external crates in [dependencies]
        dep_match = re.search(r"\[dependencies\](.*?)(\n\[|\Z)", cargo, re.S)
        if dep_match:
            dep_lines = [
                ln.strip()
                for ln in dep_match.group(1).splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            self.assertEqual(dep_lines, [], f"Expected zero Rust crate dependencies, found {dep_lines}")
        for forbidden in ("std::fs", "std::env", "std::net", "std::process", "include_bytes!", "include_str!"):
            self.assertNotIn(forbidden, src)

    def test_isolated_playback(self):
        policy = make_policy()
        with tempfile.TemporaryDirectory() as sandbox:
            shutil.copy(DEFAULT_LIB, Path(sandbox) / "libjepa_policy.so")
            for name, row in sample_examples().items():
                with self.subTest(task=name):
                    frames = bytearray()
                    digest = sha256()

                    def record(digest=digest, frames=frames):
                        controller = policy()
                        reply = None
                        while True:
                            try:
                                item = controller.send(reply)
                            except StopIteration:
                                return
                            if type(item) is int:
                                self.assertIn(item, (0, 1, 2))
                                digest.update(bytes([item]))
                                reply = yield item
                                self.assertEqual(reply.shape, (240, 320, 3))
                                self.assertEqual(reply.dtype, np.uint8)
                                frames.extend(reply.tobytes())
                            else:
                                self.assertEqual(item.shape, (14,))
                                digest.update(item.tobytes())
                                reply = yield item
                                self.assertIsNone(reply)

                    result = run(row, record)
                    self.assertTrue(result["success"], result)
                    if name == "jepa_perturbation":
                        self.assertEqual(result["shifts"], 2)
                    if name == "cube_turn":
                        self.assertTrue(result["bimanual"])
                    out = subprocess.check_output(
                        [sys.executable, "-I", "-c", PLAYBACK], input=frames, cwd=sandbox
                    )
                    self.assertEqual(out.decode().strip(), digest.hexdigest())

    def test_step_and_camera_boundary(self):
        scene = Scene(sample_examples()["cube_turn"])
        m = scene.m
        self.assertEqual(m.nu, 14)
        self.assertEqual(scene.d.time, 0.0)
        q0 = scene.d.qpos.copy()
        with mj.Renderer(m, height=240, width=320) as renderer:
            scene.renderer = renderer
            for cam in (0, 1, 2):
                frame = scene.see(cam)
                self.assertEqual(frame.shape, (240, 320, 3))
                self.assertEqual(frame.dtype, np.uint8)
                self.assertEqual(scene.d.time, 0.0)
                np.testing.assert_array_equal(scene.d.qpos, q0)
        base = scene.d.ctrl.copy()
        for k in range(1, 6):
            target = base - k * 1e-5
            scene.step(target)
            np.testing.assert_array_equal(scene.d.ctrl, target)
        with self.assertRaises(ValueError):
            scene.step(np.zeros(13))
        with self.assertRaises(ValueError):
            scene.step(np.full(14, np.nan))

    def test_negative_controls(self):
        policy = make_policy()
        for name, row in sample_examples().items():
            with self.subTest(task=name):
                self.assertFalse(Scene(row).score()["success"])
                with patch.object(
                    Scene, "see", lambda self, cam: np.full((240, 320, 3), 128, np.uint8)
                ):
                    self.assertFalse(run(row, policy)["success"])

        # Stale head camera must fail jepa_perturbation
        orig_see = Scene.see
        cached_head = None

        def stale_head(scene, cam=0):
            nonlocal cached_head
            if cam:
                return orig_see(scene, cam)
            if cached_head is None:
                cached_head = orig_see(scene, 0)
            return cached_head

        with patch.object(Scene, "see", stale_head):
            self.assertFalse(run(sample_examples()["jepa_perturbation"], policy)["success"])

    def test_splits_and_bounds(self):
        seed = int((TRIALS_DIR / "seed.txt").read_text(encoding="utf-8"))
        expected = generate(seed)
        loaded = {name: load_jsonl(TRIALS_DIR / f"{name}.jsonl") for name in ("dev", "standard", "perturbed")}
        validate_splits(loaded)
        self.assertEqual(loaded, expected)
        self.assertAlmostEqual(binom_lower(200, 200), 0.05 ** (1 / 200))
        self.assertAlmostEqual(binom_lower(1, 2), 1.0 - 0.95**0.5)
        self.assertEqual(binom_lower(0, 20), 0.0)


if __name__ == "__main__":
    unittest.main()
