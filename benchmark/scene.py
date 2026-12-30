"""MuJoCo scene runner, standard & perturbed randomization, and independent outcome scoring."""

from __future__ import annotations

import copy
import os
from cmath import exp, phase
from math import acos, asin, cos, degrees, pi, sin, sqrt
from random import Random

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np

from .rig import HAND_AWAY, PARK_Q, SLOT, WELL, xml

SEAT_Z = 0.030 + sqrt(0.007**2 - WELL**2)
REACH = 0.3
_MODEL_CACHE: dict[str, mj.MjModel] = {}


def ease(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def mate_side(row: dict) -> int:
    return Random(row["seed"] ^ 0xCA5E).choice((-1, 1))


def setup(row: dict, rng: Random) -> dict[str, tuple[complex, float]]:
    """Compute initial object poses.

    `regime == "perturbed"` (扰动泛化) widens initial XY positions and yaws across ALL 5 tasks
    beyond the standard training/test distribution to test generalization to shifted starts.
    """
    o = row["offsets"]
    perturbed = row.get("regime") == "perturbed"

    def offset(k: str, scale: float) -> complex:
        return complex(*o[k]) * scale

    def yaw(limit: float = 0.65) -> float:
        return rng.uniform(-limit, limit)

    if "J" in o:
        slots = rng.sample([-210, -70, 70, 210], 4)
        if not perturbed:
            return {n: (x + 80j + offset(n, 24), yaw(0.65)) for n, x in zip("JEPA", slots)}
        # Perturbed: shift entire row + wider per-letter XY + wider yaw while keeping >= 106 mm separation.
        row_dy = rng.uniform(-20.0, 45.0)
        poses: dict[str, tuple[complex, float]] = {}
        placed: list[complex] = []
        for n, x in zip("JEPA", slots):
            base = x + (80.0 + row_dy) * 1j + offset(n, 30.0)
            p = complex(max(-265.0, min(265.0, base.real)), max(25.0, min(185.0, base.imag)))
            for _ in range(32):
                if all(abs(p - q) >= 106.0 for q in placed):
                    break
                p = complex(
                    max(-265.0, min(265.0, x + rng.uniform(-22.0, 22.0))),
                    max(25.0, min(185.0, 80.0 + row_dy + rng.uniform(-30.0, 30.0))),
                )
            placed.append(p)
            poses[n] = (p, yaw(0.80))
        return poses

    if "cube" in o:
        scale = 92.0 if perturbed else 75.0
        ylim = 0.70 if perturbed else 0.65  # stay strictly < pi/4 (0.785) for mod-90 symmetry
        return {"cube": (20j + offset("cube", scale), yaw(ylim))}

    if "marker" in o:
        m_scale = 58.0 if perturbed else 45.0
        c_scale = 38.0 if perturbed else 25.0
        ylim = 0.80 if perturbed else 0.65
        return {
            "black": (-190 - 20j + offset("marker", m_scale), yaw(ylim)),
            "red": (190 - 20j + complex(rng.uniform(-m_scale, m_scale), rng.uniform(-m_scale, m_scale)), yaw(ylim)),
            "cup": (190j + offset("holder", c_scale), 0.0),
        }

    b_scale = 62.0 if perturbed else 50.0
    c_scale = 62.0 if perturbed else 50.0
    ylim = 0.78 if perturbed else 0.65
    bud = (-150 - 10j + offset("target", b_scale), yaw(ylim))
    p, a = case = (130 - 20j + offset("case", c_scale), yaw(ylim))
    return {"bud": bud, "mate": (p + mate_side(row) * 1000.0 * SLOT * exp(1j * a), a), "case": case}


def _template_model(task: str) -> mj.MjModel:
    if task not in _MODEL_CACHE:
        dummy = {
            "jepa": {n: (0j, 0.0) for n in "JEPA"},
            "jepa_perturbation": {n: (0j, 0.0) for n in "JEPA"},
            "cube_turn": {"cube": (0j, 0.0)},
            "marker_insertion": {"black": (0j, 0.0), "red": (0j, 0.0), "cup": (0j, 0.0)},
            "airpods_insertion": {n: (0j, 0.0) for n in ("bud", "mate", "case")},
        }[task]
        _MODEL_CACHE[task] = mj.MjModel.from_xml_string(xml(task, dummy))
    return copy.copy(_MODEL_CACHE[task])


class Scene:
    def __init__(self, row: dict, observer=None):
        self.rng = Random(row["seed"] ^ 0x5A17)
        self.row = row
        self.task = row["task"]
        self.perturbed = row.get("regime") == "perturbed"
        self.poses = setup(row, self.rng)
        self.m = m = _template_model(self.task)

        for name, (p, a) in self.poses.items():
            bid = m.body(name).id
            if m.body_jntnum[bid] == 0 or m.jnt_type[m.body_jntadr[bid]] != mj.mjtJoint.mjJNT_FREE:
                m.body_pos[bid, :2] = [p.real / 1000.0, p.imag / 1000.0]
                q = exp(0.5j * a)
                m.body_quat[bid] = [q.real, 0.0, 0.0, q.imag]

        mass_jit = 0.14 if self.perturbed else 0.10
        fric_jit = 0.14 if self.perturbed else 0.10
        cam_jit = 0.00035 if self.perturbed else 0.00025

        for idx in range(1, m.nbody):
            b = m.body(idx)
            if not b.name.startswith(("L_", "R_")) and b.mass[0]:
                density = self.rng.uniform(1.0 - mass_jit, 1.0 + mass_jit)
                b.mass[:] *= density
                b.inertia[:] *= density
        m.geom_friction[:, 0] *= [self.rng.uniform(1.0 - fric_jit, 1.0 + fric_jit) for _ in range(m.ngeom)]
        for pos in m.cam_pos:
            pos[:2] += [self.rng.uniform(-cam_jit, cam_jit) for _ in range(2)]

        self.d = d = mj.MjData(m)
        mj.mj_setConst(m, d)

        z_init = {
            "J": 0.006, "E": 0.006, "P": 0.006, "A": 0.006,
            "cube": 0.0285, "black": 0.008, "red": 0.008, "cup": 0.0,
            "bud": 0.007, "mate": SEAT_Z,
        }
        for name, (p, a) in self.poses.items():
            bid = m.body(name).id
            if m.body_jntnum[bid] > 0 and m.jnt_type[m.body_jntadr[bid]] == mj.mjtJoint.mjJNT_FREE:
                qadr = m.jnt_qposadr[m.body_jntadr[bid]]
                q = exp(0.5j * a)
                quat = np.array([q.real, 0.0, 0.0, q.imag])
                if name in ("bud", "mate"):
                    half = 0.5 * asin(4.5 / 27.5) if name == "bud" else pi / 4
                    mj.mju_mulQuat(quat, quat.copy(), np.array([cos(half), sin(half), 0.0, 0.0]))
                d.qpos[qadr : qadr + 7] = [p.real / 1000.0, p.imag / 1000.0, z_init[name], *quat]

        for i in range(2):
            q6 = PARK_Q[i][:6]
            g = PARK_Q[i][6]
            d.qpos[i * 8 : i * 8 + 8] = [*q6, g, -g]
            d.ctrl[i * 7 : i * 7 + 7] = [*q6, g]
        if "case" in self.poses:
            d.joint("lid").qpos[0] = 1.85
        mj.mj_forward(m, d)

        self.observer = observer
        self.shift = row.get("perturbation")
        if self.shift:
            self.initial_x = row["offsets"][self.shift["block"]][0]
        self.renderer = None
        self.noise = np.random.default_rng(row["seed"])
        self.frames = [0, 0, 0]
        self.bimanual = False
        self.pad_ids = [
            [{m.geom(f"{pfx}pad{finger}_{idx}").id for idx in (0, 1)} for finger in (7, 8)]
            for pfx in ("L_", "R_")
        ]
        self.robot_bodies = {idx for idx in range(1, m.nbody) if m.body(idx).name.startswith(("L_", "R_"))}
        self.camera_rng = Random(row["seed"] ^ 0xCAB1E)
        self.trigger = self.rng.uniform(105, 185)
        self.displaced = 0
        self.carry = None
        self.lift = {n: 0.0 for n in self.poses}
        self.turn_height = 0.0
        self.steps = 0
        self.tracked = {n: d.body(n).xpos for n in self.poses}
        self.tip_bodies = (d.body("L_link6"), d.body("R_link6"))

    def pose(self, n: str) -> tuple[complex, float]:
        b = self.d.body(n)
        return complex(*b.xpos[:2]) * 1000.0, phase(complex(b.xmat[0], b.xmat[3]))

    def _tip_world(self, arm: int) -> np.ndarray:
        b = self.tip_bodies[arm]
        return b.xpos + b.xmat.reshape(3, 3) @ np.array([0.0, 0.0, 0.128])

    def see(self, camera: int = 0) -> np.ndarray:
        if self.renderer is None:
            self.renderer = mj.Renderer(self.m, height=240, width=320)
        r = self.renderer
        r.update_scene(self.d, camera=("head", "wrist0", "wrist1")[camera])
        world = r.scene.lights[1]
        world.diffuse[:] = 0.045
        world.specular[:] = world.ambient[:] = 0
        light = r.scene.lights[0]
        if self.perturbed:
            light.ambient[:] = [self.camera_rng.uniform(0.42, 0.62) for _ in range(3)]
            light.diffuse[:] = self.camera_rng.uniform(0.32, 0.44)
        else:
            light.ambient[:] = [self.camera_rng.uniform(0.45, 0.58) for _ in range(3)]
            light.diffuse[:] = self.camera_rng.uniform(0.34, 0.41)
        light.specular[:] = 0
        self.frames[camera] += 1
        image = r.render()
        nlim = 2 if self.perturbed else 1
        noise = self.noise.integers(-nlim, nlim + 1, image.shape, dtype=np.int16)
        frame = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        if self.observer and hasattr(self.observer, "on_frame"):
            self.observer.on_frame(camera, frame.copy())
        return frame

    def perturb(self):
        n = self.shift["block"]
        p, _ = self.pose(n)
        tips = [self._tip_world(i) * 1000.0 for i in range(2)]
        near = min((abs(complex(t[0], t[1]) - p), t[2]) for t in tips)
        if self.displaced == 0 and near[0] < self.trigger + 60 and 40 < near[1] < 300:
            x0 = self.poses[n][0].real - 24 * self.initial_x
            to = x0 + 80j + 24 * complex(*self.shift["new_offset"])
        elif (
            self.displaced == 1
            and p.imag < -45
            and self.d.body(n).xpos[2] < 0.008
            and (near[1] > 50 or near[0] > 90)
        ):
            sign = -1 if self.poses[n][0].real > 0 else 1
            others = [self.pose(k)[0] for k in "JEPA" if k != n]
            best = (-1.0, None)
            for x0, x1, y0, y1 in ((140, 265, 158, 176), (160, 270, 176, 190)):
                for _ in range(64):
                    cand = complex(sign * self.rng.uniform(x0, x1), self.rng.uniform(y0, y1))
                    dmin = min(abs(cand - op) for op in others)
                    if dmin > best[0]:
                        best = (dmin, cand)
                    if dmin >= 102.0:
                        break
                if best[0] >= 102.0:
                    break
            to = best[1]
        else:
            return
        self.carry = dict(name=n, to=to, yaw=self.rng.uniform(-0.65, 0.65), start=self.steps, grab=None)
        self.displaced += 1

    def move_hand(self):
        c, d = self.carry, self.d
        n, t = c["name"], (self.steps - c["start"]) * 0.002
        if t >= REACH and c["grab"] is None:
            c["grab"] = self.pose(n)
            c["travel"] = 0.3 + abs(c["to"] - c["grab"][0]) / 600.0
        away = 1.0
        if c["grab"] is None:
            p, _ = self.pose(n)
            away, lift = 1.0 - ease(t / REACH), 0.0
        else:
            u = (t - REACH) / c["travel"]
            p, a = c["grab"]
            s = ease(u)
            p, a = p + (c["to"] - p) * s, a + (c["yaw"] - a) * s
            lift = 24.0 * max(0.0, min(1.0, 5.0 * u, 5.0 * (1.0 - u)))
            away = ease((t - REACH - c["travel"]) / REACH)
            if not c.get("placed"):
                q = exp(0.5j * a)
                joint = d.joint(int(self.m.body(n).jntadr[0]))
                joint.qpos[:] = [p.real / 1000.0, p.imag / 1000.0, (6.0 + lift) / 1000.0, q.real, 0, 0, q.imag]
                joint.qvel[:] = 0
                c["placed"] = u >= 1.0
        d.mocap_pos[0] = [p.real / 1000.0, p.imag / 1000.0 + 0.7 * away, (6.0 + lift) / 1000.0 + 0.14 * away]
        if away >= 1.0 and c.get("placed"):
            d.mocap_pos[0] = HAND_AWAY
            self.carry = None

    def step(self, control: np.ndarray):
        if self.steps >= 30000:
            raise TimeoutError
        if control.shape != (14,) or not np.isfinite(control).all():
            raise ValueError("Expected 14 finite joint actuator targets")
        m, d = self.m, self.d
        d.ctrl[:] = control
        if self.carry:
            self.move_hand()
        mj.mj_step(m, d)
        self.steps += 1
        if self.observer:
            self.observer(m, d)
        if self.steps % 10:
            return
        for n, pos in self.tracked.items():
            self.lift[n] = max(self.lift[n], 1000.0 * float(pos[2]))
        if "cube" in self.poses and abs(d.joint("turn").qpos[0] - pi / 2) < 0.12:
            self.turn_height = max(self.turn_height, 1000.0 * float(d.body("cube").xpos[2]))
            pairs = {tuple(sorted(ab)) for ab in d.contact.geom}

            def holds(arm: int, name: str) -> bool:
                obj = m.body(name).geomadr[0]
                return all(
                    any(tuple(sorted((pad, obj))) in pairs for pad in finger_pads)
                    for finger_pads in self.pad_ids[arm]
                )

            if d.body("cube").xpos[2] > 0.07 and holds(0, "cube") and holds(1, "face"):
                self.bimanual = True
        if self.shift and self.displaced < 2 and not self.carry:
            self.perturb()

    def score(self) -> dict:
        d = self.d
        mj.mj_forward(self.m, d)

        def z(n: str) -> float:
            return float(d.body(n).xpos[2]) * 1000.0

        def up(n: str) -> float:
            return float(d.body(n).xmat[8])

        def rel(n: str, ref: str) -> complex:
            p, a = self.pose(ref)
            return (self.pose(n)[0] - p) * exp(-1j * a)

        if "J" in self.poses:
            errors = [abs(self.pose(n)[0] - (90 * i - 135 - 75j)) for i, n in enumerate("JEPA")]
            angles = [abs(degrees(self.pose(n)[1])) for n in "JEPA"]
            ok = (
                max(errors) < 5.0
                and max(angles) < 5.0
                and min(self.lift.values()) > 50.0
                and all(abs(z(n) - 6.0) < 1.0 and up(n) > 0.99 for n in "JEPA")
                and (not self.shift or self.displaced == 2)
            )
            info = dict(mm=round(max(errors), 3), deg=round(max(angles), 3), shifts=self.displaced)
        elif "cube" in self.poses:
            turn = degrees(d.joint("turn").qpos[0])
            ok = (
                abs(turn - 90.0) < 5.0
                and self.bimanual
                and up("cube") > 0.99
                and abs(z("cube") - 28.5) < 2.0
                and abs(self.pose("cube")[0] - self.poses["cube"][0]) < 10.0
            )
            info = dict(bimanual=self.bimanual, turn=round(turn, 3), turn_z=round(float(self.turn_height), 2), z=round(z("cube"), 2))
        elif "cup" in self.poses:
            ok = all(
                abs(v) < 26.0
                and 64.0 < z(n) < 74.0
                and up("cup") > 0.99
                and d.body(n).xmat[7] > 0.96
                and self.lift[n] > 155.0
                for n in ("black", "red")
                for v in [rel(n, "cup")]
            )
            info = dict(black_z=round(z("black"), 2), red_z=round(z("red"), 2))
        else:
            slot = 1000.0 * SLOT * mate_side(self.row)
            v = rel("bud", "case") + slot
            w = rel("mate", "case") - slot
            angle = degrees(d.joint("lid").qpos[0])
            ok = (
                max(abs(v.real), abs(v.imag), abs(w.real), abs(w.imag)) < 2.5
                and all(abs(z(n) - 1000.0 * SEAT_Z) < 1.0 and d.body(n).xmat[7] > 0.99 for n in ("bud", "mate"))
                and abs(angle) < 5.0
                and self.lift["bud"] > 60.0
            )
            info = dict(
                x=round(v.real, 3),
                y=round(v.imag, 3),
                z=round(z("bud"), 2),
                lid=round(angle, 3),
                mate=round(abs(w), 3),
                mate_side=mate_side(self.row),
                lean=round(degrees(acos(min(1.0, float(d.body("bud").xmat[7])))), 3),
            )

        prop_bodies = {self.m.body(n).id for n in self.poses}
        if "cube" in self.poses:
            prop_bodies.add(self.m.body("face").id)
        if "case" in self.poses:
            prop_bodies.add(self.m.body("lid").id)
        robot_prop_contact = any(
            (int(self.m.geom_bodyid[a]) in self.robot_bodies and int(self.m.geom_bodyid[b]) in prop_bodies)
            or (int(self.m.geom_bodyid[b]) in self.robot_bodies and int(self.m.geom_bodyid[a]) in prop_bodies)
            for a, b in d.contact.geom
        )
        clear = min(self._tip_world(0)[2], self._tip_world(1)[2]) > 0.12 and not robot_prop_contact
        stable = (
            (np.max(abs(d.qvel[16:])) < 0.05 if len(d.qvel) > 16 else True)
            and np.all(np.isfinite(d.qpos))
        )
        return dict(
            success=bool(ok and clear and stable and not d.warning.number.any()),
            frames=self.frames,
            stable=bool(stable),
            clear=bool(clear),
            steps=self.steps,
            seconds=round(d.time, 3),
            **info,
        )


def run(row: dict, policy_factory, observer=None) -> dict:
    scene = Scene(row, observer)
    controller = policy_factory()
    reply = None
    try:
        while True:
            try:
                request = controller.send(reply)
            except StopIteration:
                break
            if type(request) is int and request in (0, 1, 2):
                if sum(scene.frames) >= 100:
                    raise TimeoutError
                reply = scene.see(request)
            else:
                scene.step(request)
                reply = None
    except TimeoutError:
        return {"success": False, "error": "timeout"}
    finally:
        if scene.renderer is not None:
            scene.renderer.close()
    return scene.score()
