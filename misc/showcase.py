"""Compose a five-tile showcase reel + five solo videos from media/*.mp4.

White background, black task titles, dark-green success/speedup stats. The reel
lays the five cropped head-camera clips out as a 3-over-2 grid with gaps between
tiles so each task is visually separated (04/05 sit under 01/02). Every tile is
real-time (1x) except JEPA recovery (2x); each <= 25 s, shorter tiles hold their
final success frame. The empty scene backdrop is cropped from every frame.
"""
from __future__ import annotations
import subprocess, tempfile, re
from pathlib import Path
from imageio_ffmpeg import get_ffmpeg_exe

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "media"
FF = get_ffmpeg_exe()
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# task file, short label, held-out perturbed rate (1000 trials/task), presentation speedup
TILES = [
    ("jepa",              "01  JEPA arrange",  "100.0%", 1),
    ("cube_turn",         "02  Cube turn",     "98.8%",  1),
    ("marker_insertion",  "03  Marker insert", "99.8%",  1),
    ("airpods_insertion", "04  Earbuds + lid", "99.2%",  1),
    ("jepa_perturbation", "05  JEPA recovery", "99.7%",  2),
]
BG = "0xFFFFFF"; INK = "0x000000"; GREEN = "0x15803D"; GRAY = "0x555555"; BORDER = "0xDDDDDD"


def dur(p: Path) -> float:
    err = subprocess.run([FF, "-i", str(p)], capture_output=True, text=True).stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    h, mnt, s = m.groups(); return int(h) * 3600 + int(mnt) * 60 + float(s)


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="showcase_"))
    real = {t: dur(MEDIA / f"{t}.mp4") / (2 * p) for t, _, _, p in TILES}
    tmax = max(real.values())
    print("real-time tile durations:", {t: round(real[t], 2) for t in real}, "Tmax", round(tmax, 2))

    def txt(name: str, s: str) -> str:
        f = tmp / name; f.write_text(s, encoding="utf-8"); return str(f)

    def dt(font, tf, size, color, x, y):
        return (f"drawtext=fontfile={font}:textfile={tf}:fontsize={size}:fontcolor={color}"
                f":x={x}:y={y}:expansion=none")

    inputs, graphs = [], []
    for i, (t, label, rate, p) in enumerate(TILES):
        inputs += ["-i", str(MEDIA / f"{t}.mp4")]
        k = 2 * p; pad = max(0.0, tmax - real[t])
        nf = txt(f"name{i}", label)
        sf = txt(f"stat{i}", f"\u2713 {rate}   {p}\u00d7")
        g = (f"[{i}:v]crop=640:360:0:120,setpts=PTS/{k},fps=25,"
             f"tpad=stop_mode=clone:stop_duration={pad:.3f},"
             f"pad=640:448:0:44:color={BG},"
             f"drawbox=x=0:y=44:w=640:h=360:color={BORDER}:t=2,"
             + dt(BOLD, nf, 26, INK, 16, 12) + ","
             + dt(BOLD, sf, 26, GREEN, 16, 410) + f"[t{i}]")
        graphs.append(g)

    # 3-over-2 grid, 24px gaps, bottom row (04/05) left-aligned under 01/02
    layout = "0_0|664_0|1328_0|0_472|664_472"
    grid = f"[t0][t1][t2][t3][t4]xstack=inputs=5:layout={layout}:fill={BG}[grid]"
    canvas = f"[grid]pad=2016:968:24:24:color={BG}[out]"
    chain = ";".join(graphs + [grid, canvas])
    out = MEDIA / "five-tiles.mp4"
    cmd = [FF, "-y", *inputs, "-filter_complex", chain, "-map", "[out]",
           "-t", f"{tmax:.3f}", "-r", "25", "-c:v", "libx264", "-preset", "medium",
           "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-3000:]); raise SystemExit(r.returncode)
    subprocess.run([FF, "-y", "-ss", f"{tmax*0.85:.2f}", "-i", str(out), "-vframes", "1",
                    str(MEDIA / "five-tiles.jpg")], capture_output=True, text=True)
    print("wrote", out, round(dur(out), 2), "s")

    # five individual per-task videos (each <= 25 s), same white theme
    FULL = {"jepa": "01  JEPA arrangement", "cube_turn": "02  Cube face turn",
            "marker_insertion": "03  Marker insertion", "airpods_insertion": "04  Earbuds + lid",
            "jepa_perturbation": "05  JEPA recovery"}
    for t, label, rate, p in TILES:
        k = 2 * p
        nf = txt(f"sname_{t}", FULL[t])
        sf = txt(f"sstat_{t}", f"\u2713 {rate}   {p}\u00d7 {'real-time' if p == 1 else 'speed'}")
        bf = txt(f"sbrand_{t}", "jepa")
        cf = txt(f"sctx_{t}", "held-out perturbed \u00b7 1000 trials/task")
        ch = (f"[0:v]crop=640:360:0:120,scale=960:540,setpts=PTS/{k},fps=25,"
              f"pad=1280:720:160:90:color={BG},"
              f"drawbox=x=160:y=90:w=960:h=540:color={BORDER}:t=2,"
              + dt(BOLD, nf, 34, INK, 60, 30) + ","
              + dt(BOLD, bf, 34, GREEN, "w-tw-60", 30) + ","
              + dt(BOLD, sf, 30, GREEN, 60, 656) + ","
              + dt(FONT, cf, 22, GRAY, "w-tw-60", 662) + "[out]")
        so = MEDIA / f"solo_{t}.mp4"
        cmd = [FF, "-y", "-i", str(MEDIA / f"{t}.mp4"), "-filter_complex", ch, "-map", "[out]",
               "-t", f"{real[t]:.3f}", "-r", "25", "-c:v", "libx264", "-preset", "medium",
               "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(so)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr[-2000:]); raise SystemExit(r.returncode)
        subprocess.run([FF, "-y", "-ss", f"{real[t]*0.85:.2f}", "-i", str(so), "-vframes", "1",
                        str(MEDIA / f"solo_{t}.jpg")], capture_output=True, text=True)
        print("wrote", so, round(dur(so), 2), "s")


if __name__ == "__main__":
    main()
