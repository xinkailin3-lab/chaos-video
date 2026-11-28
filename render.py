"""Preview & full 1080p 60fps video renderer for '差之毫厘：混沌的形状'.

Usage:
  python render.py --preview   # render 16 keyframe PNGs into previews/ for visual QA
  python render.py             # render full 1080p 60fps MP4 with soundtrack.wav
"""

import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

from gfx import GFX, H, W
from scenes import Director
from timeline import CUE, DURATION, FPS, MARKS, TOTAL_FRAMES

ROOT = Path(__file__).parent
PREV = ROOT / "previews"
PREV.mkdir(exist_ok=True)
OUT_MP4 = ROOT / "差之毫厘_混沌的形状_1080p60.mp4"
AUDIO_WAV = ROOT / "soundtrack.wav"


def preview_shots():
    M = MARKS
    return [
        ("01_pend_unified",     6.0),
        ("02_pend_reveal10k",   M["reveal_count"] + 2.2),
        ("03_pend_burst",       M["burst"] + 1.2),
        ("04_title_card",       M["title"] + 2.4),
        ("05_lorenz_tworuns",   M["two_runs"] + 9.0),
        ("06_lorenz_equations", M["equations"] + 2.2),
        ("07_lorenz_butterfly", M["cloud"] + 12.0),
        ("08_logistic_formula", M["formula"] + 3.0),
        ("09_logistic_notes",   M["r_four"] + 3.0),
        ("10_bifurc_sweep",     M["sweep"] + 4.4),
        ("11_bifurc_window",    M["window"] + 3.8),
        ("12_bifurc_selfsim",   M["selfsim"] + 4.5),
        ("13_feigenbaum",       M["feigenbaum"] + 6.0),
        ("14_mandel_align",     M["guide3"] + 2.8),
        ("15_mandel_mid_dive",  M["dive"] + 11.5),
        ("16_mandel_19B",       M["deep"] + 1.6),
        ("17_outro_butterfly",  M["outro_fly"] + 3.5),
        ("18_endcard",          M["endcard"] + 3.5),
    ]


def render_previews():
    t0 = time.time()
    g = GFX()
    print("GPU:", g.renderer)
    d = Director(g)
    print(f"Init done in {time.time() - t0:.1f}s")
    for name, ts in preview_shots():
        t_s = time.time()
        raw = d.render_frame(ts, int(ts * FPS))
        img = np.frombuffer(raw, np.uint8).reshape(H, W, 3)[::-1]
        out = PREV / f"{name}.png"
        Image.fromarray(img).save(out)
        print(f"  {name:22s} t={ts:6.2f}s  ({(time.time() - t_s)*1000:5.1f} ms)")
    print(f"All previews saved to {PREV} in {time.time() - t0:.1f}s")


def render_full():
    if not AUDIO_WAV.exists():
        raise FileNotFoundError(f"Missing {AUDIO_WAV}; run audio.py first.")
    t0 = time.time()
    g = GFX()
    print("GPU:", g.renderer)
    d = Director(g)
    print(f"Director initialized in {time.time() - t0:.1f}s")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y", "-v", "warning",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "pipe:0",
        "-i", str(AUDIO_WAV),
        "-vf", "vflip",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
        "-shortest",
        "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    print(f"Rendering {TOTAL_FRAMES} frames ({DURATION:.2f}s @ {FPS}fps) -> {OUT_MP4.name}")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    t_render = time.time()
    try:
        for f in range(TOTAL_FRAMES):
            t = f / FPS
            raw = d.render_frame(t, f)
            proc.stdin.write(raw)
            if (f + 1) % 600 == 0 or f + 1 == TOTAL_FRAMES:
                el = time.time() - t_render
                fps_now = (f + 1) / max(el, 1e-3)
                eta = (TOTAL_FRAMES - f - 1) / max(fps_now, 1e-3)
                print(f"  [{f + 1:5d}/{TOTAL_FRAMES}] {(f + 1)/TOTAL_FRAMES*100:5.1f}%  "
                      f"{fps_now:5.1f} fps  elapsed {el:5.1f}s  ETA {eta:5.1f}s", flush=True)
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", "replace")
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg failed ({ret}):\n{stderr}")
    except Exception:
        proc.kill()
        raise
    total_s = time.time() - t0
    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"DONE! {OUT_MP4} ({size_mb:.1f} MB) in {total_s:.1f}s")


if __name__ == "__main__":
    if "--preview" in sys.argv:
        render_previews()
    else:
        render_full()
