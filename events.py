"""Shared choreography: everything both the renderer and the audio engine
must agree on (time maps, note events, camera paths)."""

import cmath
import json
import math
from pathlib import Path

import numpy as np

from timeline import MARKS, CUE, DURATION

ROOT = Path(__file__).parent


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def smoother(x):
    x = clamp(x)
    return x * x * x * (x * (6 * x - 15) + 10)


def ramp(t, a, b):
    if b <= a:
        return 1.0 if t >= b else 0.0
    return smooth((t - a) / (b - a))


def lerp(a, b, s):
    return a + (b - a) * s


# ======================================================================= pendulum
PEND_INFO = json.loads((ROOT / "cache" / "pend_info.json").read_text()) \
    if (ROOT / "cache" / "pend_info.json").exists() else {"t_burst": 12.4, "t_fringe": 12.0, "t_full": 13.2}

_B = MARKS["burst"]


def _pend_speed(t):
    s = 0.62
    s = lerp(s, 0.20, ramp(t, _B - 6.5, _B - 0.6))
    s = lerp(s, 0.72, ramp(t, _B + 1.6, _B + 5.0))
    return s


_tg = np.arange(0.0, MARKS["scene:lorenz"] + 1.0, 1.0 / 240)
_raw = np.concatenate([[0.0], np.cumsum([_pend_speed(t) for t in _tg[:-1]]) / 240])
_k = PEND_INFO["t_burst"] / np.interp(_B + 0.25, _tg, _raw)


def pend_sim_time(t):
    """Simulation time (seconds) shown at video time t during the hook."""
    return float(np.interp(t, _tg, _raw) * _k)


def pend_outro_sim_time(t):
    t0 = MARKS["outro_pend"]
    start = PEND_INFO["t_fringe"] - 2.2
    return start + 0.85 * (t - t0)


# ======================================================================= logistic notes
NOTE_DT = 1.0 / 6.0
PENTA = [0, 3, 5, 7, 10]  # D minor pentatonic intervals
NOTE_BASE_HZ = 146.832  # D3
NOTE_STEPS = 15


def note_index(x):
    return int(round(clamp(x) * NOTE_STEPS))


def note_freq(idx):
    octv, deg = divmod(idx, 5)
    return NOTE_BASE_HZ * 2 ** (octv + PENTA[deg] / 12.0)


SWEEP_DUR = 5.6
R_SWEEP0, R_SWEEP1 = 2.8, 4.0


def _rkeys():
    M = MARKS
    return [
        (M["r_stable"], 2.8),
        (M["r_two"], 2.8), (M["r_two"] + 0.6, 3.2),
        (M["r_four"], 3.2), (M["r_four"] + 0.6, 3.5),
        (M["r_four"] + 2.0, 3.5), (M["r_four"] + 2.5, 3.555),
        (M["r_four"] + 3.9, 3.555), (M["r_four"] + 4.4, 3.5672),
        (M["r_chaos"], 3.5672), (M["r_chaos"] + 0.5, 3.72),
        (M["sweep"] - 0.3, 3.9),
    ]


_RK = _rkeys()


def sweep_progress(t):
    return smooth((t - MARKS["sweep"]) / SWEEP_DUR) if t >= MARKS["sweep"] else 0.0


def r_of(t):
    M = MARKS
    if t < M["sweep"]:
        ts, rs = zip(*_RK)
        return float(np.interp(t, ts, rs))
    if t < M["window"]:
        return lerp(R_SWEEP0, R_SWEEP1, sweep_progress(t))
    if t < M["selfsim"]:
        return lerp(R_SWEEP1, 3.835, ramp(t, M["window"], M["window"] + 0.8))
    return lerp(3.835, 3.857, ramp(t, M["selfsim"] + 0.4, M["selfsim"] + 6.4))


NOTES_START = MARKS["r_stable"]
NOTES_END = MARKS["feigenbaum"] + 0.6


def _build_notes():
    notes = []
    x = 0.08
    t = NOTES_START
    prev = None
    while t < NOTES_END:
        r = r_of(t)
        if prev is not None and prev < MARKS["sweep"] <= t:
            x = 0.31  # restart the orbit when the sweep starts
        notes.append((t, x, r))
        x = r * x * (1 - x)
        prev = t
        t += NOTE_DT
    return notes


NOTES = _build_notes()


# ======================================================================= bifurcation views
VIEW_FULL = (2.8, 4.0, 0.0, 1.0)
VIEW_WINDOW = (3.818, 3.868, 0.11, 0.995)
VIEW_SELF = (3.8406, 3.8580, 0.455, 0.555)
VIEW_FEIG = (2.94, 3.62, 0.26, 0.96)
VIEW_WIDE = (1.0, 4.0, 0.0, 1.0)


def _zoom(v0, v1, s):
    out = []
    for (a0, b0), (a1, b1) in (((v0[0], v0[1]), (v1[0], v1[1])), ((v0[2], v0[3]), (v1[2], v1[3]))):
        w0, w1 = b0 - a0, b1 - a1
        if abs(w0 - w1) < 1e-12:
            a = lerp(a0, a1, s)
            out += [a, a + w0]
            continue
        w = w0 ** (1 - s) * w1 ** s
        k = (w0 - w) / (w0 - w1)
        a = a0 + (a1 - a0) * k
        out += [a, a + w]
    return tuple(out)


def bif_view(t):
    M = MARKS
    keys = [
        (M["sweep"], VIEW_FULL),
        (M["window"] + 0.3, VIEW_FULL), (M["window"] + 3.0, VIEW_WINDOW),
        (M["selfsim"] + 0.1, VIEW_WINDOW), (M["selfsim"] + 3.2, VIEW_SELF),
        (M["feigenbaum"] - 0.4, VIEW_SELF), (M["feigenbaum"] + 2.6, VIEW_FEIG),
        (M["warp"] - 0.2, VIEW_FEIG), (M["warp"] + 1.8, VIEW_WIDE),
    ]
    if t <= keys[0][0]:
        return keys[0][1]
    for (ta, va), (tb, vb) in zip(keys, keys[1:]):
        if t <= tb:
            if va == vb:
                return va
            return _zoom(va, vb, smoother((t - ta) / (tb - ta)))
    return keys[-1][1]


def warp_amount(t):
    return smoother((t - MARKS["warp"] - 1.9) / 2.6)


FEIG_R = [3.0, 3.449490, 3.544090, 3.564407, 3.568759]


# ======================================================================= mandelbrot
MB_PERIOD = 741
MB_NUCLEUS = complex(-0.74364392462723650, 0.13182680503905203)


def _lambda(c, p):
    z, l, b = 0j, 1 + 0j, 1 + 0j
    for _ in range(1, p):
        z = z * z + c
        l = 2 * z * l
        b = b + 1 / l
    return 1 / (b * l * l)


MB_LAMBDA = _lambda(MB_NUCLEUS, MB_PERIOD)
MB_FIX = MB_NUCLEUS / (1 - MB_LAMBDA)

W, H = 1920, 1080
LAYOUT_B_SCALE = 0.00198      # complex units per pixel in the split layout
LAYOUT_B_AXIS_Y = 640.0       # screen y of the real axis
LAYOUT_B_CRE = -0.86          # real part at screen x = 960
FULL_SCALE = 3.5 / W
FULL_CENTER = complex(-0.62, 0.0)
MB_EXTRA_TURN = 0.0


def layoutB_view():
    # view = (center, scale, angle); center is the complex value at screen centre
    return complex(LAYOUT_B_CRE, (LAYOUT_B_AXIS_Y - H / 2) * LAYOUT_B_SCALE), LAYOUT_B_SCALE, 0.0


def dive_view(s):
    """Logarithmic-spiral zoom: s=0 full set, s=1 the minibrot framed gracefully."""
    lam_s = cmath.exp(s * (cmath.log(MB_LAMBDA) + 1j * MB_EXTRA_TURN))
    center = MB_FIX + (FULL_CENTER - MB_FIX) * lam_s
    # Slight scale cushion at s=1 so the entire period-741 minibrot frames at ~1.05e10x!
    pad = 1.0 ** (1.0 - s) * 1.85 ** s
    return center, FULL_SCALE * abs(lam_s) * pad, cmath.phase(lam_s) if MB_EXTRA_TURN == 0 else s * (cmath.phase(MB_LAMBDA) + MB_EXTRA_TURN)


DIVE_T0 = MARKS["dive"] + 1.6
DIVE_T1 = MARKS["deep"] + 0.9


def dive_s(t):
    x = clamp((t - DIVE_T0) / (DIVE_T1 - DIVE_T0))
    # gentle start, long constant-rate middle, soft landing
    return float(np.interp(x, np.linspace(0, 1, 401), _DIVE_CURVE))


def _dive_curve():
    xs = np.linspace(0, 1, 401)
    v = np.minimum(1.0, np.minimum(xs / 0.16, (1 - xs) / 0.22))
    v = 0.5 - 0.5 * np.cos(np.pi * np.clip(v, 0, 1))
    v = np.maximum(v, 1e-4)
    c = np.concatenate([[0], np.cumsum(v[:-1])])
    return c / c[-1]


_DIVE_CURVE = _dive_curve()


def blend_views(v0, v1, s):
    c0, s0, a0 = v0
    c1, s1, a1 = v1
    sc = s0 ** (1 - s) * s1 ** s
    return c0 + (c1 - c0) * s, sc, a0 + (a1 - a0) * s


def mandel_view(t):
    M = MARKS
    vb = layoutB_view()
    vf = dive_view(0.0)
    if t < M["dive"]:
        return vb
    if t < DIVE_T0:
        return blend_views(vb, vf, smoother((t - M["dive"]) / (DIVE_T0 - M["dive"])))
    if t < M["scene:outro"]:
        v = dive_view(dive_s(t))
        breathe = 1.0 + 0.015 * math.sin(max(0.0, t - DIVE_T1) * 0.9) * clamp((t - DIVE_T1) / 1.5)
        return v[0], v[1] * breathe, v[2]
    # outro: fly back out
    s = 1.0 - smoother((t - M["scene:outro"] - 0.2) / (M["outro_pend"] - M["scene:outro"] - 0.2))
    return dive_view(s)


def magnification(view):
    return FULL_SCALE / view[1]


if __name__ == "__main__":
    print("pend k", _k, "burst sim", pend_sim_time(_B), PEND_INFO)
    print("notes", len(NOTES))
    print("lambda", MB_LAMBDA, abs(MB_LAMBDA), math.degrees(cmath.phase(MB_LAMBDA)))
    print("final mag %.3e" % magnification(dive_view(1.0)))
