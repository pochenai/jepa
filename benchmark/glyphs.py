"""MJCF box-geom builders for uppercase J, E, P, and A blocks (SI meters)."""

import math

HEIGHT = 0.080
WIDTH = 0.060
THICKNESS = 0.012
STROKE = 0.010
DENSITY = 430

_HZ = THICKNESS / 2
_HS = STROKE / 2

COLORS = {
    "J": (0.18, 0.45, 0.88, 1.0),
    "E": (0.20, 0.72, 0.36, 1.0),
    "P": (0.86, 0.13, 0.17, 1.0),
    "A": (0.95, 0.80, 0.15, 1.0),
}


def _fmt(vals) -> str:
    return " ".join(f"{v:.6f}".rstrip("0").rstrip(".") or "0" for v in vals)


def _box(cx: float, cy: float, hx: float, hy: float, az: float, rgba) -> str:
    q = ""
    if az:
        h = az / 2
        q = f' quat="{_fmt((math.cos(h), 0.0, 0.0, math.sin(h)))}"'
    return (
        f'<geom type="box" pos="{_fmt((cx, cy, 0.0))}" '
        f'size="{_fmt((hx, hy, _HZ))}"{q} density="{DENSITY}" rgba="{_fmt(rgba)}"/>'
    )


def _a_legs():
    th = math.atan2(0.020, HEIGHT)
    hl = (HEIGHT / 2 - _HS * math.sin(th)) / math.cos(th)
    cx = WIDTH / 2 - hl * math.sin(th) - _HS * math.cos(th)
    return [(cx, 0.0, _HS, hl, +th), (-cx, 0.0, _HS, hl, -th)]


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int = 12):
    step = (a1 - a0) / n
    hl = (r + _HS) * math.tan(abs(step) / 2)
    return [
        (cx + r * math.cos(a), cy + r * math.sin(a), _HS, hl, a)
        for a in (a0 + (k + 0.5) * step for k in range(n))
    ]


_SHAPES = {
    "J": [
        (0.025, 0.015, _HS, 0.025, 0.0),
        *_arc(0.0, -0.010, 0.025, 0.0, -math.pi),
    ],
    "E": [
        (-0.025, 0.0, _HS, 0.040, 0.0),
        (0.005, 0.035, 0.025, _HS, 0.0),
        (0.0, 0.0, 0.020, _HS, 0.0),
        (0.005, -0.035, 0.025, _HS, 0.0),
    ],
    "P": [
        (-0.025, 0.0, _HS, 0.040, 0.0),
        (-0.00625, 0.035, 0.01375, _HS, 0.0),
        (-0.00625, 0.0, 0.01375, _HS, 0.0),
        *_arc(0.0075, 0.0175, 0.0175, math.pi / 2, -math.pi / 2),
    ],
    "A": [
        *_a_legs(),
        (0.0, 0.035, 0.0106, _HS, 0.0),
        (0.0, -0.007, 0.015, _HS, 0.0),
    ],
}


def glyph(name: str) -> str:
    key = name.upper()
    if key not in _SHAPES:
        raise ValueError(f"Unknown glyph {name!r}")
    rgba = COLORS[key]
    return "\n".join(_box(*spec, rgba) for spec in _SHAPES[key])
