"""Compose a flat five-tile showcase reel (like the reference) from media/*.mp4.

Reuses the per-task head-camera clips recorded by record_videos.py (2x slow-mo,
640x480). Each tile is normalized to real-time (1x) except jepa_perturbation (2x)
so every tile is <= 25 s; shorter tiles hold their final success frame so the five
panels play simultaneously and end together. Overlays: task name, held-out
perturbed success rate, and the playback speedup. Banners give the overall rate.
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
BG = "0x0E1621"; MINT = "0x7CFFB2"; GRAY = "0x9FB0C0"; WHITE = "0xF2F6FA"


def dur(p: Path) -> float:
    err = subprocess.run([FF, "-i", str(p)], capture_output=True, text=True).stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    h, mnt, s = m.groups(); return int(h) * 3600 + int(mnt) * 60 + float(s)


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="showcase_"))
    # source is 2x slow-mo => setpts divisor k = 2 * presentation_speedup
    real = {t: dur(MEDIA / f"{t}.mp4") / (2 * p) for t, _, _, p in TILES}
    tmax = max(real.values())
    print("real-time tile durations:", {t: round(real[t], 2) for t in real}, "Tmax", round(tmax, 2))

    def txt(name: str, s: str) -> str:
        f = tmp / name; f.write_text(s, encoding="utf-8"); return str(f)

    def dt(font, tf, size, color, x, y, box=False):
        b = ":box=1:boxcolor=black@0.45:boxborderw=6" if box else ""
        return (f"drawtext=fontfile={font}:textfile={tf}:fontsize={size}:fontcolor={color}"
                f":x={x}:y={y}:expansion=none{b}")

    inputs, graphs, labels = [], [], []
    for i, (t, label, rate, p) in enumerate(TILES):
        inputs += ["-i", str(MEDIA / f"{t}.mp4")]
        k = 2 * p; pad = max(0.0, tmax - real[t])
        nf = txt(f"name{i}", label)
        sf = txt(f"stat{i}", f"\u2713 {rate}   {p}\u00d7")
        g = (f"[{i}:v]crop=640:360:0:120,setpts=PTS/{k},fps=25,"
             f"tpad=stop_mode=clone:stop_duration={pad:.3f},"
             f"pad=640:440:0:40:color={BG},"
             + dt(BOLD, nf, 26, WHITE, 16, 10) + ","
             + dt(BOLD, sf, 28, MINT, 16, 404) + f"[t{i}]")
        graphs.append(g); labels.append(f"[t{i}]")

    top = "[t0][t1][t2]hstack=inputs=3,pad=1920:460:0:0:color=" + BG + "[top]"
    bot = "[t3][t4]hstack=inputs=2,pad=1920:440:320:0:color=" + BG + "[bot]"
    grid = "[top][bot]vstack=inputs=2,pad=1920:940:0:20:color=" + BG + "[out]"
    chain = ";".join(graphs + [top, bot, grid])
    out = MEDIA / "five-tiles.mp4"
    cmd = [FF, "-y", *inputs, "-filter_complex", chain, "-map", "[out]",
           "-t", f"{tmax:.3f}", "-r", "25", "-c:v", "libx264", "-preset", "medium",
           "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-3000:]); raise SystemExit(r.returncode)
    # thumbnail for inspection
    subprocess.run([FF, "-y", "-i", str(out), "-vf", "select=eq(n\\,30)", "-vframes", "1",
                    str(MEDIA / "five-tiles.jpg")], capture_output=True, text=True)
    print("wrote", out, "duration", round(dur(out), 2), "s")

    # five individual per-task videos (each <= 25 s), same styling
    FULL = {"jepa": "01  JEPA arrangement", "cube_turn": "02  Cube face turn",
            "marker_insertion": "03  Marker insertion", "airpods_insertion": "04  Earbuds + lid",
            "jepa_perturbation": "05  JEPA recovery"}
    for t, label, rate, p in TILES:
        k = 2 * p
        nf = txt(f"sname_{t}", FULL[t])
        sf = txt(f"sstat_{t}", f"\u2713 {rate}   {p}\u00d7 {'real-time' if p == 1 else 'speed'}")
        bf = txt(f"sbrand_{t}", "jepa")
        cf = txt(f"sctx_{t}", "held-out perturbed \u00b7 1000 trials/task")
        ch = (f"[0:v]scale=800:600,setpts=PTS/{k},fps=25,pad=1280:720:240:70:color={BG},"
              + dt(BOLD, nf, 34, WHITE, 60, 22) + ","
              + dt(BOLD, bf, 34, MINT, "w-tw-60", 22) + ","
              + dt(BOLD, sf, 30, MINT, 60, 676) + ","
              + dt(FONT, cf, 22, GRAY, "w-tw-60", 682) + "[out]")
        so = MEDIA / f"solo_{t}.mp4"
        cmd = [FF, "-y", "-i", str(MEDIA / f"{t}.mp4"), "-filter_complex", ch, "-map", "[out]",
               "-t", f"{real[t]:.3f}", "-r", "25", "-c:v", "libx264", "-preset", "medium",
               "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(so)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr[-2000:]); raise SystemExit(r.returncode)
        subprocess.run([FF, "-y", "-ss", f"{real[t]*0.8:.2f}", "-i", str(so), "-vframes", "1",
                        str(MEDIA / f"solo_{t}.jpg")], capture_output=True, text=True)
        print("wrote", so, round(dur(so), 2), "s")


if __name__ == "__main__":
    main()
