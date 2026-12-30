"""MJCF builder for dual AgileX PiPER 6-DOF arms (primitive geoms), table, cameras and 5 task props.

Kinematic chain, joint limits and link inertias follow MuJoCo Menagerie's AgileX PiPER model
(MIT-licensed, https://github.com/google-deepmind/mujoco_menagerie/tree/main/agilex_piper).
Primitive collision/visual geometry keeps the repository lightweight with zero binary mesh blobs.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from math import atan2, cos, pi, sin, sqrt, tan

from .glyphs import glyph

BASE_POS = ((-0.22, -0.26, 0.0), (0.22, -0.26, 0.0))
BASE_YAW = pi / 2

# Parked joint targets (6 arm joints + gripper opening in metres)
PARK_Q = (
    (0.55, 0.28, -0.50, 0.0, 0.35, 0.0, 0.035),
    (-0.55, 0.28, -0.50, 0.0, 0.35, 0.0, 0.035),
)

# Exact AgileX PiPER kinematic constants (metres / radians)
U, V = 0.28358, 0.028726
A, B = 0.24221, 0.068514
ALPHA = atan2(V, U)
LIMITS = (
    (-2.618, 2.618),
    (0.0, 3.14),
    (-2.697, 0.0),
    (-1.832, 1.832),
    (-1.22, 1.22),
    (-3.14, 3.14),
)

SERVO_GAINS = {
    "joint1": ("400", "14"),
    "joint2": ("400", "14"),
    "joint3": ("400", "14"),
    "joint4": ("240", "9"),
    "joint5": ("200", "7"),
    "joint6": ("160", "5"),
    "gripper": ("1800", "20"),
}

# Props in metres
SLOT, WELL = 0.015, 0.0045
CASE_X, CASE_Y, HINGE_Z = 0.029, 0.012, 0.0445
CUP_R, CUP_WALL, CUP_H = 0.033, 0.003, 0.088
HAND_AWAY = (0.0, -0.3, -0.6)

SOLID = 'group="3"'
SLICK = SOLID + ' priority="1" friction=".2 .001 .0001"'
ALONG_Y = f'euler="{pi / 2} 0 0"'
ROUND = 'condim="6" friction=".65 .002 .0006"'
WHITE, INK = ".96 .96 .95", {"black": ".06 .065 .075", "red": ".86 .07 .11"}

INERTIAS = [
    ("0.00131676 0.000310289 -0.00922875", "0.557105 0.432155 0.377373 0.600388", "0.097868", "9.25942e-05 8.3083e-05 7.69469e-05"),
    ("0.148794 -0.00242027 0.00175155", "-0.0249063 0.70684 0.00803509 0.706889", "0.290889", "0.00177549 0.00173142 0.00014552"),
    ("-0.0996835 0.0349477 0.000508026", "0.0777021 0.702287 -0.0990541 0.700674", "0.290848", "0.000241946 0.000222224 0.000100384"),
    ("0.000276465 -0.00102804 -0.00472831", "0.492305 0.505285 0.503294 0.499017", "0.127087", "4.87057e-05 4.10595e-05 3.82001e-05"),
    ("8.82262e-05 0.0566829 -0.0019612", "0.507447 0.490986 0.506887 0.494466", "0.144711", "0.001 0.001 0.001"),
    ("0.0010312 0.0121761 0.0315481", "0.0230402 0.707091 0.0373344 0.70576", "1.2", "0.001 0.001 0.001"),
]


def vec(*values) -> str:
    return " ".join(f"{v:.7g}" if isinstance(v, float) else str(v) for v in values)


def xyz(p: complex, z: float) -> str:
    return vec(p.real / 1000.0, p.imag / 1000.0, z / 1000.0)


def box(size: str, pos: str, color: str, mass=None, extra: str = "") -> str:
    w = "" if mass is None else f'mass="{mass}"'
    return f'<geom type="box" size="{size}" pos="{pos}" rgba="{color} 1" {w} {extra}/>'


def skin(kind: str, size: str, pos: str, color: str, extra: str = "") -> str:
    return (
        f'<geom type="{kind}" size="{size}" pos="{pos}" rgba="{color} 1" material="gloss" '
        f'mass="0" contype="0" conaffinity="0" group="2" {extra}/>'
    )


def mesh_skin(mesh: str, pos: str, color: str) -> str:
    return (
        f'<geom type="mesh" mesh="{mesh}" pos="{pos}" rgba="{color} 1" material="gloss" '
        f'mass="0" contype="0" conaffinity="0" group="2"/>'
    )


def part(name: str, point: complex, z: float, yaw: float, content: str, free: bool = True) -> str:
    joint = "<freejoint/>" if free else ""
    return f'<body name="{name}" pos="{xyz(point, z)}" euler="0 0 {yaw}">{joint}{content}</body>'


def _build_arm(index: int) -> ET.Element:
    pfx = "L_" if index == 0 else "R_"
    s2 = sqrt(0.5)
    base = ET.Element(
        "body",
        {
            "name": pfx + "base_link",
            "childclass": "piper",
            "gravcomp": "1",
            "pos": vec(*BASE_POS[index]),
            "euler": f"0 0 {BASE_YAW}",
        },
    )
    ET.SubElement(
        base,
        "inertial",
        {
            "pos": "-0.00979275 1.82906e-06 0.04101",
            "quat": "0.692988 -0.137524 -0.137826 0.69416",
            "mass": "0.162549",
            "diaginertia": "0.000269445 0.000227478 0.000221437",
        },
    )
    ET.SubElement(
        base,
        "geom",
        {"type": "cylinder", "pos": "0 0 0.045", "size": "0.048 0.045", "rgba": ".12 .13 .15 1"},
    )

    # Exact Menagerie AgileX PiPER link frames
    link_specs = [
        ("link1", "0 0 0.123", vec(s2, 0.0, 0.0, -s2)),
        ("link2", "0 0 0", "0.5 0.5 -0.5 -0.5"),
        ("link3", vec(U, V, 0.0), vec(cos(ALPHA / 2), 0.0, 0.0, sin(ALPHA / 2))),
        ("link4", vec(-A, B, 0.0), "0.544767 -0.544769 -0.450809 0.450808"),
        ("link5", "0 0 0", vec(s2, s2, 0.0, 0.0)),
        ("link6", "0 0.091 0.0014165", vec(0.0, 0.0, -s2, -s2)),
    ]

    cur = base
    for j, ((lname, pos, quat), lim, (ipos, iquat, imass, idiag)) in enumerate(
        zip(link_specs, LIMITS, INERTIAS), 1
    ):
        cur = ET.SubElement(
            cur, "body", {"name": pfx + lname, "pos": pos, "quat": quat, "gravcomp": "1"}
        )
        ET.SubElement(
            cur, "inertial", {"pos": ipos, "quat": iquat, "mass": imass, "diaginertia": idiag}
        )
        ET.SubElement(
            cur,
            "joint",
            {"name": pfx + f"joint{j}", "axis": "0 0 1", "range": vec(*lim)},
        )
        if j == 1:
            ET.SubElement(cur, "geom", {"type": "sphere", "pos": "0 0 0", "size": "0.036", "rgba": ".15 .16 .18 1"})
        elif j == 2:
            ET.SubElement(
                cur,
                "geom",
                {
                    "type": "capsule",
                    "fromto": vec(0.035, 0.0035, 0.0, U - 0.015, V - 0.0015, 0.0),
                    "size": "0.025",
                    "rgba": ".14 .15 .17 1",
                },
            )
            ET.SubElement(cur, "geom", {"type": "cylinder", "pos": vec(U, V, 0.0), "size": "0.032 0.032", "rgba": ".22 .24 .27 1"})
        elif j == 3:
            ET.SubElement(
                cur,
                "geom",
                {
                    "type": "capsule",
                    "fromto": vec(0.0, 0.0, 0.0, -A * 0.78, B * 0.78, 0.0),
                    "size": "0.019",
                    "rgba": ".13 .14 .16 1",
                },
            )
        elif j == 4:
            ET.SubElement(cur, "geom", {"type": "cylinder", "pos": "0 0 -0.02", "size": "0.022 0.022", "rgba": ".24 .26 .29 1"})
        elif j == 5:
            ET.SubElement(cur, "geom", {"type": "sphere", "pos": "0 0 0", "size": "0.020", "rgba": ".12 .13 .15 1"})
            ET.SubElement(cur, "geom", {"type": "capsule", "fromto": "0 0.015 0 0 0.086 0.0014", "size": "0.019", "rgba": ".14 .15 .17 1"})
        elif j == 6:
            ET.SubElement(cur, "geom", {"type": "cylinder", "pos": "0 0 0.028", "size": "0.022 0.028", "rgba": ".16 .17 .19 1"})
            ET.SubElement(cur, "geom", {"type": "box", "pos": "0 0 0.062", "size": "0.014 0.036 0.012", "rgba": ".14 .15 .17 1"})
            # Wrist camera on back of link6 looking forward/down between fingers (12 deg inward)
            ET.SubElement(
                cur,
                "camera",
                {
                    "name": f"wrist{index}",
                    "pos": "-0.062 0 0.032",
                    "xyaxes": "0 -1 0 -0.9781476 0 0.2079117",
                    "fovy": "52",
                },
            )
            ET.SubElement(
                cur,
                "geom",
                {
                    "type": "box",
                    "size": "0.011 0.022 0.009",
                    "pos": "-0.056 0 0.026",
                    "rgba": "0.94 0.95 0.97 1",
                    "contype": "0",
                    "conaffinity": "0",
                    "mass": "0",
                    "group": "2",
                },
            )
            # Two mirrored fingers with rubberized pads matching Menagerie link7/link8 exact pad positions
            for fnum, axis, frange, sign in (
                (7, "0 0 -1", "0 0.035", -1),
                (8, "0 0 1", "-0.035 0", 1),
            ):
                fquat = vec(0.0, 0.0, s2, s2) if fnum == 7 else vec(0.0, 0.0, -s2, s2)
                fb = ET.SubElement(
                    cur,
                    "body",
                    {"name": pfx + f"link{fnum}", "pos": "0 0 0.13503", "quat": fquat, "gravcomp": "1"},
                )
                ET.SubElement(
                    fb,
                    "inertial",
                    {
                        "pos": f"0 {sign * 0.046767} -0.00921",
                        "quat": "1 0 0 0",
                        "mass": "0.02648",
                        "diaginertia": "0.001 0.001 0.001",
                    },
                )
                ET.SubElement(
                    fb,
                    "joint",
                    {"name": pfx + f"joint{fnum}", "axis": axis, "class": "finger", "range": frange},
                )
                # Two pad boxes per finger (identical offsets & sizes to Menagerie)
                for idx, (sx, sy, py) in enumerate(((0.012, 0.015, 0.015), (0.015, 0.015, 0.045))):
                    ET.SubElement(
                        fb,
                        "geom",
                        {
                            "name": f"{pfx}pad{fnum}_{idx}",
                            "type": "box",
                            "size": vec(sx, sy, 0.0025),
                            "pos": vec(0.0, sign * py, -0.0025),
                            "rgba": ".12 .13 .15 1",
                            "friction": "1.6 0.005 0.002",
                            "condim": "6",
                            "priority": "2",
                        },
                    )
    return base


def outline(hx: float, hy: float, radius: float, steps: int = 10):
    cx, cy = hx - radius, hy - radius
    return [
        (sx * cx + radius * cos(a), sy * cy + radius * sin(a))
        for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)))
        for a in [(k + j / steps) * pi / 2 for j in range(steps + 1)]
    ]


def loft(name: str, rings) -> ET.Element:
    pts = [(x, y, ring[3]) for ring in rings for x, y in outline(*ring[:3])]
    n, k = len(outline(1, 1, 0.5)), len(rings)
    faces = []
    for r in range(k):
        for i in range(n):
            p, q = r * n + i, r * n + (i + 1) % n
            u, v = ((r + 1) % k) * n + i, ((r + 1) % k) * n + (i + 1) % n
            faces += [(p, q, v), (p, v, u)]
    return ET.Element(
        "mesh",
        {
            "name": name,
            "inertia": "shell",
            "vertex": " ".join(f"{c:.6f}" for p in pts for c in p),
            "face": " ".join(str(i) for f in faces for i in f),
        },
    )


def slab(hx, hy, radius, z0, z1, bevel):
    e = 1e-5
    return [
        (e, e, e / 2, z0),
        (hx - bevel, hy - bevel, radius - bevel, z0),
        (hx, hy, radius, z0 + bevel),
        (hx, hy, radius, z1 - bevel),
        (hx - bevel, hy - bevel, radius - bevel, z1),
        (e, e, e / 2, z1),
    ]


def prop_meshes() -> list[ET.Element]:
    r, t, h, b = CUP_R, CUP_WALL, CUP_H, 0.0009
    circle = lambda q, z: (q, q, q * 0.99999, z)
    return [
        loft(
            "cup_mesh",
            [
                circle(1e-5, 0),
                circle(r + t - b, 0),
                circle(r + t, b),
                circle(r + t, h - b),
                circle(r + t - b, h),
                circle(r + b, h),
                circle(r, h - b),
                circle(r, 0.003),
                circle(1e-5, 0.003),
            ],
        ),
        loft("case_mesh", slab(CASE_X, CASE_Y, 0.0095, 0, 0.0300, 0.0015)),
        loft(
            "rim_mesh",
            [
                (CASE_X, CASE_Y, 0.0095, 0.028),
                (CASE_X, CASE_Y, 0.0095, 0.0335),
                (CASE_X - 0.0006, CASE_Y - 0.0006, 0.0089, 0.034),
                (CASE_X - 0.0012, CASE_Y - 0.0012, 0.0083, 0.034),
                (CASE_X - 0.0018, CASE_Y - 0.0018, 0.0077, 0.0335),
                (CASE_X - 0.0018, CASE_Y - 0.0018, 0.0077, 0.028),
            ],
        ),
        loft("lid_mesh", slab(CASE_X, CASE_Y, 0.0095, 0, 0.0030, 0.0012)),
        loft("dock_mesh", slab(0.045, 0.034, 0.006, 0, 0.0020, 0.0006)),
    ]


def cubies(layers, end: int, end_color: str, y0: float) -> str:
    pitch, half, lift = 0.019, 0.0083, 0.0286
    cells, out = (-pitch, 0, pitch), ""
    for y in layers:
        for t in cells:
            for color, sign, axis in (
                (".98 .83 .05", 1, 2),
                (".95 .95 .93", -1, 2),
                (".80 .08 .12", 1, 0),
                (".98 .43 .04", -1, 0),
            ):
                pos, size = [t, y - y0, t], [half] * 3
                pos[axis], size[axis] = sign * lift, 0.0003
                out += skin("box", vec(*size), vec(*pos), color)
    for x in cells:
        for z in cells:
            out += skin("box", vec(half, 0.0003, half), vec(x, end * lift - y0, z), end_color)
    return out


def marker(ink: str) -> str:
    out = f'<geom type="cylinder" size=".008 .065" {ALONG_Y} mass=".018" {ROUND} {SOLID}/>'
    for r, half, y, color in (
        (".0077", ".0455", "-.0155", WHITE),
        (".008", ".0165", ".0465", ink),
        (".0072", ".001", ".064", ink),
        (".0078", ".006", "-.010", ink),
        (".0078", ".001", ".001", ink),
        (".0079", ".003", "-.062", ink),
    ):
        out += skin("cylinder", f"{r} {half}", f"0 {y} 0", color, ALONG_Y)
    return out


def cup() -> str:
    n, color = 24, ".45 .72 .58"
    out = f'<geom type="cylinder" size="{CUP_R + CUP_WALL} .0015" pos="0 0 .0015" mass=".06" {SOLID}/>'
    mid, half = CUP_R + CUP_WALL / 2, (CUP_R + CUP_WALL) * tan(pi / n)
    for k in range(n):
        a = 2 * pi * k / n
        out += box(
            vec(CUP_WALL / 2, half, CUP_H / 2),
            vec(mid * cos(a), mid * sin(a), CUP_H / 2),
            color,
            0.19 / n,
            f'euler="0 0 {a}" {SOLID}',
        )
    return out + mesh_skin("cup_mesh", "0 0 0", color)


def earbud() -> str:
    white, dark = ".97 .97 .98", ".08 .08 .09"
    out = f'<geom type="sphere" size=".007" rgba="{white} 1" material="gloss" mass=".004" {ROUND}/>'
    out += (
        f'<geom type="capsule" size=".0025 .0115" pos="0 -.016 0" {ALONG_Y} rgba="{white} 1" '
        f'material="gloss" mass=".001" {ROUND}/>'
    )
    out += skin("ellipsoid", ".0028 .0018 .0006", "0 .002 .0065", dark)
    return out + skin("cylinder", ".00256 .0008", "0 -.0265 0", ".70 .72 .75", ALONG_Y)


def case() -> str:
    white, seam = ".90 .91 .93", ".60 .62 .66"
    out = ""
    side, rim = (CASE_X - SLOT - WELL) / 2, 0.0009
    parts = [(CASE_X, (CASE_Y - WELL) / 2, 0.015, 0, s * (CASE_Y + WELL) / 2, 0.015) for s in (-1, 1)]
    parts += [(side, WELL, 0.015, s * (CASE_X - side), 0, 0.015) for s in (-1, 1)]
    parts += [(SLOT - WELL, WELL, 0.015, 0, 0, 0.015)]
    parts += [(CASE_X - 0.008, rim, 0.002, 0, -CASE_Y + rim, 0.032)]
    parts += [(rim, CASE_Y - 0.008, 0.002, s * (CASE_X - rim), 0, 0.032) for s in (-1, 1)]
    parts += [(CASE_X - 0.008, 0.001, HINGE_Z / 2 - 0.015, 0, CASE_Y - 0.001, HINGE_Z / 2 + 0.015)]
    for hx, hy, hz, x, y, z in parts:
        out += box(vec(hx, hy, hz), vec(x, y, z), white, None, SLICK)
    out += mesh_skin("dock_mesh", "0 0 0", ".33 .33 .35")
    out += mesh_skin("case_mesh", "0 0 0", white) + mesh_skin("rim_mesh", "0 0 0", white)
    for s in (-1, 1):
        out += skin("box", vec(WELL, WELL, 0.0002), vec(s * SLOT, 0, 0.0300), ".10 .10 .12")
    out += skin("box", vec(CASE_X - 0.008, 0.001, HINGE_Z / 2 - 0.015), vec(0, CASE_Y - 0.001, HINGE_Z / 2 + 0.015), white)
    out += skin("cylinder", ".0009 .0002", f"0 {-CASE_Y - 0.0001} .019", ".20 .85 .45", ALONG_Y)
    lid = box(vec(CASE_X, CASE_Y, 0.0015), f"0 {-CASE_Y} .0015", white, 0.010, SOLID)
    lid += box(vec(CASE_X - 0.008, rim, 0.002), vec(0, -2 * CASE_Y + rim, -0.002), white, 0.001, SOLID)
    lid += mesh_skin("lid_mesh", f"0 {-CASE_Y} 0", white)
    lid += skin("box", vec(CASE_X - 0.008, rim, 0.002), vec(0, -2 * CASE_Y + rim, -0.002), white)
    lid += skin("cylinder", ".0012 .009", "0 0 0", seam, f'euler="0 {pi / 2} 0"')
    return out + f"""
      <body name="lid" pos="0 {CASE_Y} {HINGE_Z}">
        <joint name="lid" type="hinge" axis="-1 0 0" range="0 1.85" damping=".00008"/>
        {lid}</body>"""


def hand() -> str:
    flesh, sleeve = ".86 .64 .52", ".20 .42 .50"
    out = ""

    def limb(color, radius, *points):
        nonlocal out
        for p, q in zip(points, points[1:]):
            out += (
                f'<geom type="capsule" size="{radius}" fromto="{vec(*p, *q)}" rgba="{color} 1" '
                f'mass="0" contype="0" conaffinity="0" group="2"/>'
            )

    for x, y, r in ((0.014, 0, 0.0078), (-0.005, 0.002, 0.0082), (-0.024, 0.008, 0.0078), (-0.041, 0.018, 0.0068)):
        limb(flesh, r, (x, y, 0.010), (x, y + 0.016, 0.036), (0.9 * x, y + 0.050 - 0.3 * y, 0.052), (0.8 * x, 0.082, 0.050))
    limb(flesh, 0.0092, (0.024, -0.006, 0.010), (0.040, 0.022, 0.030), (0.034, 0.062, 0.042), (0.014, 0.100, 0.048))
    for x in (-0.026, -0.010, 0.008):
        limb(flesh, 0.0145, (x, 0.082, 0.047), (0.5 * x - 0.004, 0.135, 0.050))
    limb(flesh, 0.024, (-0.006, 0.135, 0.051), (-0.006, 0.190, 0.060))
    limb(sleeve, 0.034, (-0.006, 0.190, 0.061), (-0.012, 0.62, 0.17))
    return f'<body name="hand" mocap="true" pos="{vec(*HAND_AWAY)}">{out}</body>'


def props(task: str, poses: dict) -> str:
    def prop(name: str, z: float, geoms: str, free: bool = True) -> str:
        p, a = poses[name]
        return part(name, p, z, a, geoms, free)

    if task.startswith("jepa"):
        letters = "".join(prop(n, 6, glyph(n)) for n in "JEPA")
        return letters + (hand() if task == "jepa_perturbation" else "")
    if task == "cube_turn":
        black = ".03 .03 .035"
        base = box(".0285 .019 .0285", "0 -.0095 0", black, 0.056, SOLID)
        base += skin("box", ".0284 .0188 .0284", "0 -.0095 0", black)
        base += cubies((-0.019, 0), -1, ".04 .60 .27", 0)
        face = box(".0285 .0095 .0285", "0 0 0", black, 0.028, SOLID)
        face += skin("box", ".0284 .0093 .0284", "0 0 0", black)
        face += cubies((0.019,), 1, ".04 .28 .78", 0.019)
        return prop(
            "cube",
            28.5,
            base
            + f"""
            <body name="face" pos="0 .019 0">
              <joint name="turn" type="hinge" axis="0 1 0" frictionloss=".003" damping=".0004"/>
              {face}</body>""",
        )
    if task == "marker_insertion":
        return prop("cup", 0, cup()) + "".join(prop(n, 8, marker(INK[n])) for n in ("black", "red"))
    if task != "airpods_insertion":
        raise ValueError(task)
    return prop("bud", 7, earbud()) + prop("mate", 36, earbud()) + prop("case", 0, case(), False)


def xml(task: str, poses: dict) -> str:
    root = ET.Element("mujoco", {"model": f"dual_piper_{task}"})
    ET.SubElement(root, "compiler", {"angle": "radian"})
    ET.SubElement(
        root,
        "option",
        {
            "timestep": "0.002",
            "integrator": "implicitfast",
            "cone": "elliptic",
            "impratio": "10",
            "iterations": "25",
        },
    )

    defaults = ET.SubElement(root, "default")
    ET.SubElement(
        defaults,
        "geom",
        {"friction": "0.65 0.002 0.0001", "solref": "0.005 1", "solimp": "0.95 0.99 0.001"},
    )
    piper_def = ET.SubElement(defaults, "default", {"class": "piper"})
    ET.SubElement(piper_def, "joint", {"frictionloss": "0.3", "armature": "0.005"})
    ET.SubElement(piper_def, "position", {"inheritrange": "1", "forcerange": "-100 100"})
    finger_def = ET.SubElement(piper_def, "default", {"class": "finger"})
    ET.SubElement(finger_def, "joint", {"frictionloss": "0", "type": "slide"})
    ET.SubElement(finger_def, "position", {"forcerange": "-16 16"})

    assets = ET.SubElement(root, "asset")
    ET.SubElement(
        assets,
        "material",
        {
            "name": "table_mat",
            "rgba": ".13 .33 .66 1" if task == "airpods_insertion" else ".88 .87 .86 1",
            "specular": "0",
            "shininess": "0",
        },
    )
    ET.SubElement(assets, "material", {"name": "gloss", "specular": ".3", "shininess": ".5"})
    assets.extend(prop_meshes())

    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", {"offwidth": "640", "offheight": "480"})
    ET.SubElement(vis, "quality", {"offsamples": "4"})

    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(
        wb,
        "camera",
        {"name": "head", "pos": "0 -0.42 0.65", "euler": f"{pi / 4} 0 0", "fovy": "43"},
    )
    ET.SubElement(wb, "light", {"pos": "0 -0.25 1.25"})
    ET.SubElement(wb, "geom", {"name": "table", "type": "plane", "size": "0.75 0.55 0.02", "material": "table_mat"})
    for name, size, pos in (
        ("wall_back", ".80 .01 .6", "0 .57 .56"),
        ("wall_left", ".01 .60 .6", "-.79 -.02 .56"),
        ("wall_right", ".01 .60 .6", ".79 -.02 .56"),
    ):
        ET.SubElement(
            wb,
            "geom",
            {"name": name, "type": "box", "size": size, "pos": pos, "rgba": ".50 .52 .49 1", "contype": "0", "conaffinity": "0"},
        )

    for i in range(2):
        wb.append(_build_arm(i))

    prop_wrapper = ET.fromstring(f"<props>{props(task, poses)}</props>")
    for child in prop_wrapper:
        wb.append(child)

    contact = ET.SubElement(root, "contact")
    eq = ET.SubElement(root, "equality")
    act = ET.SubElement(root, "actuator")
    for pfx in ("L_", "R_"):
        for b1, b2 in (
            ("base_link", "link1"),
            ("link1", "link3"),
            ("link2", "link4"),
            ("link3", "link5"),
            ("link4", "link6"),
            ("link5", "link7"),
            ("link5", "link8"),
        ):
            ET.SubElement(contact, "exclude", {"body1": pfx + b1, "body2": pfx + b2})
        ET.SubElement(
            eq,
            "joint",
            {"joint1": pfx + "joint8", "joint2": pfx + "joint7", "polycoef": "0 -1 0 0 0"},
        )
        for j in range(1, 7):
            kp, kv = SERVO_GAINS[f"joint{j}"]
            ET.SubElement(
                act,
                "position",
                {"name": pfx + f"joint{j}", "joint": pfx + f"joint{j}", "class": "piper", "kp": kp, "kv": kv},
            )
        kp, kv = SERVO_GAINS["gripper"]
        ET.SubElement(
            act,
            "position",
            {"name": pfx + "gripper", "joint": pfx + "joint7", "class": "finger", "kp": kp, "kv": kv, "forcerange": "-16 16"},
        )

    return ET.tostring(root, encoding="unicode")
