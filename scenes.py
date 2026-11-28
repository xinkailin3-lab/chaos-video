"""Visual scenes, typography, HUD, and subtitles for '差之毫厘：混沌的形状'.

Each scene class renders into GFX:
  1. draw_hdr(g, t)     -- HDR linear pass (lines, points, density, fractals)
  2. post_params(t)     -- bloom / exposure / chroma / flash / fade overrides
  3. draw_overlay(g, t) -- crisp LDR text, equations, diagrams, HUD
"""

import cmath
import math
from pathlib import Path

import moderngl
import numpy as np

from events import (
    DIVE_T0,
    DIVE_T1,
    FEIG_R,
    FULL_SCALE,
    LAYOUT_B_AXIS_Y,
    LAYOUT_B_CRE,
    LAYOUT_B_SCALE,
    MB_NUCLEUS,
    MB_PERIOD,
    NOTE_DT,
    NOTES,
    NOTES_END,
    NOTES_START,
    PEND_INFO,
    R_SWEEP0,
    R_SWEEP1,
    bif_view,
    clamp,
    dive_s,
    lerp,
    magnification,
    mandel_view,
    note_index,
    pend_outro_sim_time,
    pend_sim_time,
    r_of,
    ramp,
    smooth,
    smoother,
    sweep_progress,
    warp_amount,
)
from gfx import (
    F_LATIN,
    F_LATIN_I,
    F_MATH,
    F_MONO,
    F_SANS,
    F_SERIF,
    GFX,
    H,
    W,
    look_at,
    perspective,
)
from sims import bifurcation_cloud, lorenz_step
from timeline import CUE, CUES, DURATION, MARKS, scene_range

ROOT = Path(__file__).parent
CACHE = ROOT / "cache"

# Refined cinematic palette (linear HDR friendly)
COL_CYAN = np.array([0.22, 0.78, 1.00], np.float32)
COL_ICE = np.array([0.62, 0.94, 1.00], np.float32)
COL_GOLD = np.array([1.00, 0.76, 0.30], np.float32)
COL_AMBER = np.array([1.00, 0.56, 0.22], np.float32)
COL_ROSE = np.array([1.00, 0.36, 0.56], np.float32)
COL_VIOLET = np.array([0.58, 0.44, 1.00], np.float32)
COL_WHITE = np.array([0.96, 0.98, 1.00], np.float32)

# sRGB tuple colors for text
TXT_WHITE = (245, 248, 255)
TXT_SOFT = (190, 206, 228)
TXT_MUTED = (130, 150, 178)
TXT_GOLD = (255, 214, 128)
TXT_CYAN = (128, 224, 255)
TXT_ROSE = (255, 132, 168)


def spectrum(u):
    """Smooth high-aesthetic palette over u in [0, 1] (ice-blue -> cyan -> gold -> rose -> violet)."""
    u = np.asarray(u, np.float32)
    stops = np.array([
        [0.14, 0.52, 1.00],
        [0.25, 0.90, 0.95],
        [1.00, 0.82, 0.36],
        [1.00, 0.40, 0.58],
        [0.56, 0.42, 1.00],
    ], np.float32)
    x = np.clip(u, 0.0, 0.9999) * (len(stops) - 1)
    i = x.astype(np.int32)
    f = (x - i)[..., None]
    return stops[i] * (1.0 - f) + stops[i + 1] * f


def draw_act_header(g: GFX, en: str, cn: str, alpha: float):
    if alpha <= 0.01:
        return
    # vertical gold accent line
    pts = np.array([[72, 54], [72, 114]], np.float32)
    col = np.array([[1.0, 0.82, 0.45, alpha * 0.85]] * 2, np.float32)
    g.overlay_lines(pts, col, width=2.2, gain=1.0, feather=0.8)
    g.text(en, 92, 68, size=18, path=F_MONO, color=TXT_GOLD, alpha=alpha * 0.85,
           anchor=(0.0, 0.5), spacing=2.6, shadow=0.5)
    g.text(cn, 92, 98, size=28, path=F_SANS, color=TXT_WHITE, alpha=alpha * 0.95,
           anchor=(0.0, 0.5), weight=500, spacing=2.0, shadow=0.6)


def draw_subtitle(g: GFX, t: float):
    # Hide subtitles during title card and endcard
    if t >= MARKS["endcard"] - 0.1:
        return
    for c in CUES:
        if c.start - 0.15 <= t <= c.end + 0.25:
            a_in = ramp(t, c.start - 0.12, c.start + 0.14)
            a_out = 1.0 - ramp(t, c.end + 0.02, c.end + 0.24)
            a = a_in * a_out
            if a > 0.01:
                g.text(c.sub, W / 2, H - 72, size=42, path=F_SANS, color=TXT_WHITE,
                       alpha=a, anchor=(0.5, 0.5), weight=500, spacing=1.4, shadow=0.85)
            break


def draw_starfield(g: GFX, t: float, alpha: float = 1.0):
    if alpha <= 0.01:
        return
    if not hasattr(draw_starfield, "_data"):
        rng = np.random.default_rng(42)
        n = 160
        pos = np.column_stack([rng.uniform(0, W, n), rng.uniform(0, H, n)]).astype(np.float32)
        vel = np.column_stack([rng.uniform(-6, 6, n), rng.uniform(-4, 4, n)]).astype(np.float32)
        phase = rng.uniform(0, 2 * np.pi, n).astype(np.float32)
        sz = rng.uniform(1.8, 4.4, n).astype(np.float32)
        tint = np.where(rng.random((n, 1)) > 0.35, COL_ICE, COL_GOLD).astype(np.float32)
        draw_starfield._data = (pos, vel, phase, sz, tint)
    pos, vel, phase, sz, tint = draw_starfield._data
    p = np.empty_like(pos)
    p[:, 0] = (pos[:, 0] + vel[:, 0] * t) % W
    p[:, 1] = (pos[:, 1] + vel[:, 1] * t) % H
    tw = 0.45 + 0.55 * np.sin(t * 1.1 + phase)
    col = np.column_stack([tint, tw * 0.22 * alpha]).astype(np.float32)
    g.points(p, col, size=1.0, sizes=sz, gain=1.0, hard=0.0)


def format_distance(meters: float) -> str:
    if meters < 1e-6:
        return f"{meters * 1e9:5.1f} nm"
    if meters < 1e-3:
        return f"{meters * 1e6:5.1f} μm"
    if meters < 1e-2:
        return f"{meters * 1e3:5.2f} mm"
    if meters < 1.0:
        return f"{meters * 1e2:5.1f} cm"
    return f"{meters:5.2f} m"


# ==============================================================================
# SCENE 1: 10,000 DOUBLE PENDULUMS (HOOK + TITLE)
# ==============================================================================
class PendulumScene:
    def __init__(self):
        self.rec = np.load(CACHE / "pendulums.npy")  # (F, 2, 10000) float32
        self.spread = np.load(CACHE / "pend_spread.npy")
        self.n_frames = len(self.rec)
        self.n = self.rec.shape[2]
        # Subsample 900 rods evenly for luminous silky ribbon; draw all 10,000 bobs
        self.rod_idx = np.linspace(0, self.n - 1, 900, dtype=np.int32)
        self.rod_cols = spectrum(self.rod_idx / (self.n - 1))
        self.bob_cols = spectrum(np.arange(self.n) / (self.n - 1))
        self.trail_pts = []
        self.last_acc_t = -1.0

    def sample(self, sim_t: float):
        f = clamp(sim_t * 60.0, 0.0, self.n_frames - 1.001)
        i = int(f)
        frac = f - i
        t1 = self.rec[i, 0] * (1.0 - frac) + self.rec[i + 1, 0] * frac
        t2 = self.rec[i, 1] * (1.0 - frac) + self.rec[i + 1, 1] * frac
        sp = float(self.spread[i] * (1.0 - frac) + self.spread[i + 1] * frac)
        return t1, t2, sp

    def render_pendulums(self, g: GFX, sim_t: float, pivot=(960.0, 445.0), L=235.0,
                         dim=1.0, show_trails=True, trail_decay=0.92, single_glow=1.0):
        t1, t2, sp = self.sample(sim_t)
        px, py = pivot
        # All 10,000 bob positions
        x1 = px + L * np.sin(t1)
        y1 = py + L * np.cos(t1)
        x2 = x1 + L * np.sin(t2)
        y2 = y1 + L * np.cos(t2)

        # Divergence factor in [0, 1]
        div = clamp(math.log10(max(sp, 1e-10) / 1e-3) / 3.3)  # 0 until ~1mm, 1 at ~2m
        fringe = clamp(math.log10(max(sp, 1e-10) / 1e-4) / 2.2)

        # Accumulate trails of bob2 in HDR buffer
        if show_trails:
            g.acc_begin(trail_decay)
            # Sample 1200 bobs into trail buffer so trails stay silky and distinct
            sub = np.linspace(0, self.n - 1, 1200, dtype=np.int32)
            pts_tr = np.column_stack([x2[sub], y2[sub]]).astype(np.float32)
            # Scale intensity down when overlapped, up when fanned out
            a_tr = lerp(0.0028, 0.042, div) * dim
            c_tr = np.column_stack([self.bob_cols[sub], np.full(len(sub), a_tr, np.float32)])
            g.points(pts_tr, c_tr, size=lerp(9.0, 5.2, div), gain=1.0, hard=0.0)
            g.acc_draw(gain=1.15)

        # Rod ribbon (900 pendulums)
        ri = self.rod_idx
        n_r = len(ri)
        # Segment 1: pivot -> joint1, Segment 2: joint1 -> bob2
        pos = np.empty((n_r * 4, 2), np.float32)
        pos[0::4, 0] = px
        pos[0::4, 1] = py
        pos[1::4, 0] = x1[ri]
        pos[1::4, 1] = y1[ri]
        pos[2::4, 0] = x1[ri]
        pos[2::4, 1] = y1[ri]
        pos[3::4, 0] = x2[ri]
        pos[3::4, 1] = y2[ri]

        # When tightly overlapping, keep per-rod alpha tiny so 900 additive rods equal 1 crisp glowing rod!
        a_rod = lerp(0.0020, 0.036, div) * dim
        col = np.empty((n_r * 4, 4), np.float32)
        rc = self.rod_cols * lerp(0.25, 1.0, fringe) + COL_ICE * (1.0 - lerp(0.25, 1.0, fringe))
        col[0::4, :3] = rc * 0.55
        col[1::4, :3] = rc * 0.85
        col[2::4, :3] = rc * 0.90
        col[3::4, :3] = rc * 1.15
        col[:, 3] = a_rod
        col[0::4, 3] *= 0.65
        g.lines(pos, col, width=lerp(3.0, 1.6, div), gain=1.05, feather=1.1)

        # All 10,000 bobs as luminous particles
        pts2 = np.column_stack([x2, y2]).astype(np.float32)
        a_bob = lerp(0.00045, 0.045, div) * dim
        cb = self.bob_cols * lerp(0.3, 1.0, fringe) + COL_WHITE * (1.0 - lerp(0.3, 1.0, fringe))
        c_bob = np.column_stack([cb, np.full(self.n, a_bob, np.float32)])
        g.points(pts2, c_bob, size=lerp(14.0, 6.5, div), gain=1.2, hard=0.0)

        # When still unified, add a crisp hero pendulum overlay (pivot, joint, bright bob)
        hero_a = (1.0 - smooth((sp - 0.004) / 0.06)) * dim * single_glow
        if hero_a > 0.01:
            mx1, my1 = float(x1[self.n // 2]), float(y1[self.n // 2])
            mx2, my2 = float(x2[self.n // 2]), float(y2[self.n // 2])
            hero_pos = np.array([[px, py], [mx1, my1], [mx1, my1], [mx2, my2]], np.float32)
            hero_col = np.array([
                [0.72, 0.88, 1.0, 0.7 * hero_a],
                [0.85, 0.95, 1.0, 0.95 * hero_a],
                [0.90, 0.96, 1.0, 0.95 * hero_a],
                [1.00, 0.90, 0.70, 1.0 * hero_a],
            ], np.float32)
            g.lines(hero_pos, hero_col, width=3.4, gain=1.1, feather=1.2)
            g.points(np.array([[mx1, my1], [mx2, my2]], np.float32),
                     np.array([[0.75, 0.92, 1.0, 0.9 * hero_a],
                               [1.0, 0.88, 0.65, 1.15 * hero_a]], np.float32),
                     size=16.0, gain=1.2, hard=0.25)

        # Pivot jewel always visible
        g.points(np.array([[px, py]], np.float32),
                 np.array([[0.95, 0.92, 0.82, 0.85 * dim]], np.float32),
                 size=13.0, gain=1.1, hard=0.45)
        return sp, div

    def draw_hdr(self, g: GFX, t: float):
        s0, s1 = scene_range("pendulum")
        lt = t - s0
        if lt < 0.03 or abs(t - self.last_acc_t) > 0.25:
            g.acc_reset()
            # Warm up 10 trail steps when jumping directly to a preview frame
            for k in range(10, 0, -1):
                tt = max(s0, t - k / 60.0)
                st = pend_sim_time(tt)
                self._warm_trail(g, st)
        self.last_acc_t = t

        draw_starfield(g, t, alpha=0.85)
        sim_t = pend_sim_time(t)
        # During title card, gently dim the chaotic swirl behind the typography
        title_dim = 1.0 - 0.58 * ramp(t, MARKS["title"] - 0.3, MARKS["title"] + 0.9)
        self._sp, self._div = self.render_pendulums(
            g, sim_t, pivot=(960.0, 450.0), L=235.0,
            dim=title_dim, show_trails=True, trail_decay=0.925,
        )

    def _warm_trail(self, g: GFX, sim_t: float):
        t1, t2, sp = self.sample(sim_t)
        div = clamp(math.log10(max(sp, 1e-10) / 1e-3) / 3.3)
        x2 = 960.0 + 235.0 * (np.sin(t1) + np.sin(t2))
        y2 = 450.0 + 235.0 * (np.cos(t1) + np.cos(t2))
        sub = np.linspace(0, self.n - 1, 1200, dtype=np.int32)
        g.acc_begin(0.925)
        pts_tr = np.column_stack([x2[sub], y2[sub]]).astype(np.float32)
        a_tr = lerp(0.0028, 0.042, div)
        c_tr = np.column_stack([self.bob_cols[sub], np.full(len(sub), a_tr, np.float32)])
        g.points(pts_tr, c_tr, size=lerp(9.0, 5.2, div), gain=1.0, hard=0.0)

    def post_params(self, t: float):
        s0, s1 = scene_range("pendulum")
        fade = ramp(t, s0, s0 + 1.0) * (1.0 - ramp(t, s1 - 0.8, s1))
        bt = t - MARKS["burst"]
        pulse = math.exp(-((bt - 0.55) / 0.75) ** 2) if -0.5 < bt < 3.0 else 0.0
        return dict(
            exposure=1.08 + 0.16 * pulse,
            bloom=0.68 + 0.25 * pulse,
            chroma=0.45 * pulse,
            flash=0.04 * pulse,
            fade=fade,
            vignette=0.58,
        )

    def draw_overlay(self, g: GFX, t: float):
        M = MARKS
        hud_out = 1.0 - ramp(t, M["title"] - 0.5, M["title"] + 0.2)

        # Count HUD: "N = 1" -> jumps to "N = 10,000" at reveal_count
        a_cnt = ramp(t, 2.2, 3.0) * hud_out
        if a_cnt > 0.01:
            rev = ramp(t, M["reveal_count"], M["reveal_count"] + 0.65)
            n_val = int(round(10 ** (4.0 * smoother(rev))))
            col_n = TXT_GOLD if rev > 0.2 else TXT_WHITE
            g.text("DOUBLE PENDULUMS", 1830, 66, size=16, path=F_MONO, color=TXT_MUTED,
                   alpha=a_cnt * 0.85, anchor=(1.0, 0.5), spacing=2.2)
            g.text(f"N = {n_val:,}", 1830, 106, size=42, path=F_MONO, color=col_n,
                   alpha=a_cnt, anchor=(1.0, 0.5), glow=0.35 * rev)

        # Initial difference & live divergence meter
        a_diff = ramp(t, CUE["p4"].start, CUE["p4"].start + 0.6) * hud_out
        if a_diff > 0.01:
            g.text("INITIAL SPREAD", 1830, 166, size=15, path=F_MONO, color=TXT_MUTED,
                   alpha=a_diff * 0.8, anchor=(1.0, 0.5), spacing=2.0)
            g.math("init_spread", ["Δθ", ("_", "0"), " = 10", ("^", "−9"), " {rad}"],
                   1830, 200, size=34, color=TXT_CYAN, alpha=a_diff, anchor=(1.0, 0.5))

            # Live divergence bar (log scale from 1 nm to 2 m)
            sp = max(self._sp, 5e-10)
            frac = clamp((math.log10(sp) - (-9.3)) / (0.35 - (-9.3)))
            g.text("LIVE DIVERGENCE", 1830, 254, size=15, path=F_MONO, color=TXT_MUTED,
                   alpha=a_diff * 0.8, anchor=(1.0, 0.5), spacing=2.0)
            sp_col = TXT_ROSE if sp > 0.08 else (TXT_GOLD if sp > 1e-4 else TXT_CYAN)
            g.text(format_distance(sp), 1830, 286, size=30, path=F_MONO, color=sp_col,
                   alpha=a_diff, anchor=(1.0, 0.5), glow=0.35 if sp > 0.08 else 0.0)
            # Minimal progress bar
            bx0, bx1, by = 1580.0, 1830.0, 316.0
            g.overlay_lines(np.array([[bx0, by], [bx1, by]], np.float32),
                            np.array([[0.45, 0.55, 0.72, 0.25 * a_diff]] * 2, np.float32), width=3.0)
            fill_c = COL_ROSE if sp > 0.08 else (COL_GOLD if sp > 1e-4 else COL_CYAN)
            g.overlay_lines(np.array([[bx0, by], [lerp(bx0, bx1, frac), by]], np.float32),
                            np.array([[*fill_c, 0.92 * a_diff]] * 2, np.float32), width=3.5)

        # Main Title Card
        a_title = ramp(t, M["title"] + 0.2, M["title"] + 1.2) * (1.0 - ramp(t, M["scene:lorenz"] - 0.9, M["scene:lorenz"] - 0.1))
        if a_title > 0.01:
            line_w = 340.0 * smoother(ramp(t, M["title"] + 0.4, M["title"] + 1.5))
            g.text("差之毫厘", W / 2, H / 2 - 68, size=116, path=F_SERIF, color=TXT_WHITE,
                   alpha=a_title, weight=700, spacing=24.0, shadow=0.85, glow=0.22)
            g.overlay_lines(np.array([[W / 2 - line_w, H / 2 + 16], [W / 2 + line_w, H / 2 + 16]], np.float32),
                            np.array([[1.0, 0.80, 0.42, 0.85 * a_title]] * 2, np.float32), width=2.0)
            g.text("混沌的形状", W / 2, H / 2 + 76, size=48, path=F_SANS, color=TXT_GOLD,
                   alpha=a_title * 0.96, weight=400, spacing=18.0, shadow=0.75)
            g.text("THE SHAPE OF CHAOS", W / 2, H / 2 + 136, size=20, path=F_MONO, color=TXT_SOFT,
                   alpha=a_title * 0.78, spacing=7.5, shadow=0.6)


# ==============================================================================
# SCENE 2: LORENZ ATTRACTOR (1961 WEATHER + 3D BUTTERFLY)
# ==============================================================================
class LorenzScene:
    def __init__(self):
        # 1) Two-run divergence curves (0.506127 vs 0.506000)
        dt = 0.005
        n_steps = 5600  # 28 Lorenz time units
        pa = np.array([0.506127, 0.506127, 20.0], np.float64)
        pb = np.array([0.506000, 0.506000, 20.0], np.float64)
        self.run_a = np.zeros((n_steps, 3), np.float32)
        self.run_b = np.zeros((n_steps, 3), np.float32)
        for i in range(n_steps):
            self.run_a[i] = pa
            self.run_b[i] = pb
            pa = lorenz_step(pa, dt)
            pb = lorenz_step(pb, dt)

        # 2) Hero 3D ribbons (two long trajectories on the attractor)
        p1 = np.array([1.0, 1.0, 20.0], np.float64)
        p2 = np.array([-1.0, -1.0, 20.0], np.float64)
        for _ in range(800):
            p1 = lorenz_step(p1, 0.005)
            p2 = lorenz_step(p2, 0.005)
        self.rib_n = 7200
        self.rib1 = np.zeros((self.rib_n, 3), np.float32)
        self.rib2 = np.zeros((self.rib_n, 3), np.float32)
        for i in range(self.rib_n):
            self.rib1[i] = p1
            self.rib2[i] = p2
            p1 = lorenz_step(p1, 0.005)
            p2 = lorenz_step(p2, 0.005)

        # 3) 3D Particle cloud (1100 particles born as a tight ball, blooming into butterfly)
        rng = np.random.default_rng(1961)
        self.cloud_n = 1100
        self.cloud_frames = 1800  # 30s at 60fps
        p = np.zeros((3, self.cloud_n), np.float64)
        p[0] = 0.5 + rng.normal(0, 0.22, self.cloud_n)
        p[1] = 0.5 + rng.normal(0, 0.22, self.cloud_n)
        p[2] = 20.0 + rng.normal(0, 0.22, self.cloud_n)
        self.cloud = np.zeros((self.cloud_frames, self.cloud_n, 3), np.float32)
        self.cloud_col = spectrum(np.linspace(0.05, 0.92, self.cloud_n))
        for f in range(self.cloud_frames):
            self.cloud[f] = p.T
            for _ in range(3):
                p = lorenz_step(p, 0.0052)

        self.center = np.array([0.0, 0.0, 24.5], np.float32)

    def _camera(self, t_rel: float, dist=68.0, elev=0.18, az0=-0.78, sweep=0.58):
        # Oscillate gently around the iconic open-wings butterfly front angle (-pi/4)
        az = az0 + sweep * math.sin(t_rel * 0.19)
        el = elev + 0.14 * math.sin(t_rel * 0.13 + 0.4)
        eye = self.center + np.array([
            dist * math.cos(el) * math.sin(az),
            dist * math.cos(el) * math.cos(az),
            dist * math.sin(el),
        ], np.float32)
        proj = perspective(math.radians(44.0), W / H, 0.5, 400.0)
        view = look_at(eye, self.center, [0.0, 0.0, 1.0])
        return proj @ view

    def draw_butterfly(self, g: GFX, t_rel: float, alpha: float = 1.0,
                       dist=68.0, sweep=0.52, az0=-0.78, ribbon_frac=1.0, show_cloud=True):
        if alpha <= 0.005:
            return
        mvp = self._camera(t_rel, dist=dist, az0=az0, sweep=sweep)
        n = max(4, int(self.rib_n * clamp(ribbon_frac)))
        # Ribbon 1 (cyan -> ice, controlled alpha so wings stay luminous & crisp without blowing out)
        u1 = np.linspace(0, 1, n, dtype=np.float32)
        c1 = np.empty((n, 4), np.float32)
        c1[:, :3] = COL_CYAN * (1 - u1[:, None]) + COL_ICE * u1[:, None]
        c1[:, 3] = (0.055 + 0.125 * (u1 ** 1.5)) * alpha
        g.polyline(self.rib1[:n], c1, width=1.8, mvp=mvp, gain=0.95, feather=1.1)

        # Ribbon 2 (amber -> gold -> rose)
        c2 = np.empty((n, 4), np.float32)
        c2[:, :3] = COL_GOLD * (1 - u1[:, None]) + COL_ROSE * u1[:, None]
        c2[:, 3] = (0.050 + 0.115 * (u1 ** 1.5)) * alpha
        g.polyline(self.rib2[:n], c2, width=1.7, mvp=mvp, gain=0.95, feather=1.1)

        # Bright leading tips of ribbons
        tips = np.stack([self.rib1[n - 1], self.rib2[n - 1]])
        tip_c = np.array([[0.75, 0.98, 1.0, 1.2 * alpha], [1.0, 0.86, 0.55, 1.2 * alpha]], np.float32)
        g.points(tips, tip_c, size=15.0, mvp=mvp, gain=1.25, hard=0.15)

        if show_cloud:
            fi = int(clamp(t_rel * 60.0, 0, self.cloud_frames - 1))
            fi_prev = max(0, fi - 4)
            p_now = self.cloud[fi]
            p_old = self.cloud[fi_prev]
            seg = np.empty((self.cloud_n * 2, 3), np.float32)
            seg[0::2] = p_old
            seg[1::2] = p_now
            sc = np.empty((self.cloud_n * 2, 4), np.float32)
            sc[0::2, :3] = self.cloud_col * 0.45
            sc[1::2, :3] = self.cloud_col * 1.05
            sc[0::2, 3] = 0.03 * alpha
            sc[1::2, 3] = 0.24 * alpha
            g.lines(seg, sc, width=1.5, mvp=mvp, gain=0.95, feather=0.9)
            pc = np.column_stack([self.cloud_col, np.full(self.cloud_n, 0.42 * alpha, np.float32)])
            g.points(p_now, pc, size=5.2, mvp=mvp, gain=1.05, hard=0.1)

    def draw_hdr(self, g: GFX, t: float):
        M = MARKS
        s0, s1 = scene_range("lorenz")
        draw_starfield(g, t, alpha=0.9)

        # Phase A: 1961 weather chart comparison (fades cleanly BEFORE equations arrive)
        chart_a = ramp(t, s0 + 0.5, s0 + 1.4) * (1.0 - ramp(t, M["equations"] - 0.8, M["equations"] + 0.35))
        if chart_a > 0.01:
            x0, x1 = 170.0, 1750.0
            y_mid, y_amp = 545.0, 11.5
            grid = []
            for gy in (-20, -10, 0, 10, 20):
                yy = y_mid - gy * y_amp
                grid += [[x0, yy], [x1, yy]]
            g.lines(np.array(grid, np.float32),
                    np.array([[0.32, 0.46, 0.68, 0.16 * chart_a]] * len(grid), np.float32), width=1.2)

            prog_a = smoother(clamp((t - (s0 + 1.0)) / (M["equations"] - (s0 + 2.2))))
            na = max(2, int(prog_a * len(self.run_a)))
            xs = np.linspace(x0, x1, len(self.run_a), dtype=np.float32)
            pts_a = np.column_stack([xs[:na], y_mid - self.run_a[:na, 0] * y_amp]).astype(np.float32)
            ca = np.broadcast_to(np.array([*COL_CYAN, 0.90 * chart_a], np.float32), (na, 4))
            g.polyline(pts_a, ca, width=2.8, gain=1.05)
            g.points(pts_a[-1:], np.array([[0.7, 0.96, 1.0, 1.2 * chart_a]], np.float32), size=13.0, gain=1.15)

            if t >= M["two_runs"] - 0.1:
                prog_b = smoother(clamp((t - M["two_runs"]) / (M["equations"] - M["two_runs"] - 0.8)))
                nb = max(2, int(prog_b * len(self.run_b)))
                pts_b = np.column_stack([xs[:nb], y_mid - self.run_b[:nb, 0] * y_amp]).astype(np.float32)
                cb = np.broadcast_to(np.array([*COL_GOLD, 0.90 * chart_a], np.float32), (nb, 4))
                g.polyline(pts_b, cb, width=2.8, gain=1.05)
                g.points(pts_b[-1:], np.array([[1.0, 0.88, 0.55, 1.2 * chart_a]], np.float32), size=13.0, gain=1.15)

                n_cmp = min(na, nb)
                diff = np.abs(self.run_a[:n_cmp, 0] - self.run_b[:n_cmp, 0])
                step = 18
                idx = np.arange(0, n_cmp, step)
                d_sub = diff[idx]
                m = d_sub > 1.5
                if np.any(m):
                    ix = idx[m]
                    bar_pos = np.empty((len(ix) * 2, 2), np.float32)
                    bar_pos[0::2, 0] = xs[ix]
                    bar_pos[0::2, 1] = y_mid - self.run_a[ix, 0] * y_amp
                    bar_pos[1::2, 0] = xs[ix]
                    bar_pos[1::2, 1] = y_mid - self.run_b[ix, 0] * y_amp
                    bar_col = np.broadcast_to(np.array([*COL_ROSE, 0.20 * chart_a], np.float32), (len(ix) * 2, 4))
                    g.lines(bar_pos, bar_col, width=2.2, gain=1.0)

        # Phase B: 3D Butterfly attractor (subtle silhouette during equations, full bloom at cloud)
        if t >= M["equations"] + 0.1:
            fly_a = lerp(0.28, 1.0, ramp(t, M["cloud"] - 0.2, M["cloud"] + 1.4)) * ramp(t, M["equations"] + 0.1, M["equations"] + 1.4)
            t_cloud = max(0.0, t - M["cloud"])
            rib_frac = lerp(0.16, 1.0, smoother(clamp((t - M["equations"]) / 9.5)))
            dist = lerp(82.0, 67.0, smoother(clamp(t_cloud / 12.0)))
            show_c = t >= M["cloud"] - 0.2
            self.draw_butterfly(
                g, t_cloud, alpha=fly_a, dist=dist,
                sweep=0.46, az0=-0.78, ribbon_frac=rib_frac, show_cloud=show_c,
            )

    def post_params(self, t: float):
        s0, s1 = scene_range("lorenz")
        fade = ramp(t, s0, s0 + 0.8) * (1.0 - ramp(t, s1 - 0.8, s1))
        return dict(exposure=1.05, bloom=0.72, vignette=0.56, fade=fade)

    def draw_overlay(self, g: GFX, t: float):
        M = MARKS
        s0, s1 = scene_range("lorenz")
        ha = ramp(t, s0 + 0.5, s0 + 1.3) * (1.0 - ramp(t, s1 - 1.0, s1 - 0.2))
        draw_act_header(g, "ACT I · STRANGE ATTRACTOR", "洛伦兹与蝴蝶效应", ha)

        # Weather run badges during 2D comparison (fade cleanly before equations)
        ca = ramp(t, s0 + 1.0, s0 + 1.8) * (1.0 - ramp(t, M["equations"] - 0.8, M["equations"] + 0.25))
        if ca > 0.01:
            g.text("ROYAL McBEE LGP-30 · 1961 WEATHER SIMULATION", 170, 224, size=17, path=F_MONO,
                   color=TXT_MUTED, alpha=ca * 0.85, anchor=(0.0, 0.5), spacing=2.2)
            g.text("RUN A   x0 = 0.506127", 170, 268, size=26, path=F_MONO,
                   color=TXT_CYAN, alpha=ca, anchor=(0.0, 0.5))
            b_a = ramp(t, M["two_runs"], M["two_runs"] + 0.5) * ca
            if b_a > 0.01:
                g.text("RUN B   x0 = 0.506", 590, 268, size=26, path=F_MONO,
                       color=TXT_GOLD, alpha=b_a, anchor=(0.0, 0.5))
                g.text("Δ = 0.000127  (< 0.02%)", 950, 268, size=22, path=F_MONO,
                       color=TXT_ROSE, alpha=b_a * 0.95, anchor=(0.0, 0.5))

        # Lorenz differential equations (enter prominently, then settle neatly top-right)
        eq_in = ramp(t, M["equations"], M["equations"] + 0.9)
        eq_out = 1.0 - ramp(t, s1 - 1.2, s1 - 0.3)
        eq_a = eq_in * eq_out
        if eq_a > 0.01:
            settle = smoother(ramp(t, M["cloud"] + 0.4, M["cloud"] + 2.2))
            ex = lerp(W / 2 - 200.0, 1525.0, settle)
            ey = lerp(310.0, 118.0, settle)
            sc = lerp(1.0, 0.60, settle)
            dy = lerp(136.0, 82.0, settle)
            g.math("lor1", [("frac", "{d}x", "{d}t"), " = σ(y − x)"],
                   ex, ey, size=54, color=TXT_WHITE, alpha=eq_a, anchor=(0.0, 0.5), scale=sc)
            g.math("lor2", [("frac", "{d}y", "{d}t"), " = x(ρ − z) − y"],
                   ex, ey + dy, size=54, color=TXT_WHITE, alpha=eq_a, anchor=(0.0, 0.5), scale=sc)
            g.math("lor3", [("frac", "{d}z", "{d}t"), " = xy − βz"],
                   ex, ey + 2 * dy, size=54, color=TXT_WHITE, alpha=eq_a, anchor=(0.0, 0.5), scale=sc)
            g.text("σ = 10    ρ = 28    β = 8/3", ex + 10, ey + 2.85 * dy,
                   size=max(16, int(24 * sc)), path=F_MONO, color=TXT_GOLD, alpha=eq_a * 0.90, anchor=(0.0, 0.5))


# ==============================================================================
# SCENE 3 & 4 SHARED BIFURCATION CLOUD (GPU STATIC VBOs FOR 60FPS SPEED)
# ==============================================================================
class BifurcationClouds:
    """Precomputed high-resolution bifurcation point clouds uploaded once to GPU."""

    def __init__(self, g: GFX):
        rng = np.random.default_rng(2026)
        # Wide cloud [1.0, 4.0] for full view & warp to Mandelbrot
        r_w, x_w = bifurcation_cloud(1.0, 4.0, 0.0, 1.0, cols=2800, samples=420, skip=500, seeds=2, rng=rng)
        # Dense zoom cloud for [2.8, 4.0]
        r_f, x_f = bifurcation_cloud(2.8, 4.0, 0.0, 1.0, cols=2400, samples=520, skip=500, seeds=2, rng=rng)
        # Ultra-dense period-3 window [3.816, 3.870]
        r_p, x_p = bifurcation_cloud(3.816, 3.870, 0.10, 1.0, cols=2200, samples=500, skip=700, seeds=2, rng=rng)
        # Ultra-dense self-similar mini-bifurcation [3.840, 3.859]
        r_s, x_s = bifurcation_cloud(3.840, 3.859, 0.450, 0.560, cols=2200, samples=550, skip=900, seeds=2, rng=rng)

        self.clouds = {
            "wide": self._upload(g, r_w, x_w),
            "full": self._upload(g, r_f, x_f),
            "win": self._upload(g, r_p, x_p),
            "self": self._upload(g, r_s, x_s),
        }

    def _upload(self, g: GFX, r, x):
        data = np.empty((len(r), 2), np.float32)
        data[:, 0] = r
        data[:, 1] = x
        vbo = g.ctx.buffer(data.tobytes())
        vao = g.ctx.vertex_array(g.p_den, [(vbo, "2f", "in_rx")])
        return vao, len(r)

    def render(self, g: GFX, view, rect, lb, warp, reveal, gain=1.25, k=0.28):
        r0, r1, x0, x1 = view
        g.density_begin()
        p = g.p_den
        p["u_view"].value = view
        p["u_rect"].value = rect
        p["u_lb"].value = lb
        p["u_warp"].value = warp
        p["u_reveal"].value = reveal

        # Choose appropriate clouds so every zoom level stays razor-sharp!
        if r0 < 2.75 or warp > 0.001:
            vao, n = self.clouds["wide"]
            vao.render(moderngl.POINTS, vertices=n)
        if r1 > 2.8 and r0 < 4.0 and (r1 - r0) > 0.08:
            vao, n = self.clouds["full"]
            vao.render(moderngl.POINTS, vertices=n)
        if r1 > 3.816 and r0 < 3.870 and (r1 - r0) < 0.35:
            vao, n = self.clouds["win"]
            vao.render(moderngl.POINTS, vertices=n)
        if r1 > 3.840 and r0 < 3.859 and (r1 - r0) < 0.09:
            vao, n = self.clouds["self"]
            vao.render(moderngl.POINTS, vertices=n)

        g.density_resolve(k=k, gain=gain)


# ==============================================================================
# SCENE 3: LOGISTIC MAP (SONIFICATION + BIFURCATION + FEIGENBAUM)
# ==============================================================================
BIF_RECT = (150.0, 165.0, 1770.0, 900.0)
LB_PARAM = (LAYOUT_B_CRE, LAYOUT_B_SCALE, 275.0, 102.0)


class LogisticScene:
    def __init__(self, clouds: BifurcationClouds):
        self.clouds = clouds
        self.note_ts = np.array([n[0] for n in NOTES], np.float64)

    def _draw_sonification(self, g: GFX, t: float, alpha: float):
        if alpha <= 0.01:
            return
        r = r_of(t)
        # Left box: Cobweb diagram (x_n vs x_{n+1})
        cx0, cy0, cw = 180.0, 230.0, 560.0
        cx1, cy1 = cx0 + cw, cy0 + cw

        # Box frame & diagonal y = x
        frame = np.array([
            [cx0, cy0], [cx1, cy0], [cx1, cy0], [cx1, cy1],
            [cx1, cy1], [cx0, cy1], [cx0, cy1], [cx0, cy0],
        ], np.float32)
        g.lines(frame, np.broadcast_to(np.array([0.36, 0.50, 0.72, 0.35 * alpha], np.float32), (8, 4)), width=1.6)
        g.lines(np.array([[cx0, cy1], [cx1, cy0]], np.float32),
                np.array([[0.45, 0.60, 0.82, 0.35 * alpha]] * 2, np.float32), width=1.5)

        # Parabola y = r x (1 - x)
        xs = np.linspace(0.0, 1.0, 200, dtype=np.float32)
        ys = np.clip(r * xs * (1.0 - xs), 0.0, 1.0)
        p_pts = np.column_stack([cx0 + xs * cw, cy1 - ys * cw]).astype(np.float32)
        g.polyline(p_pts, np.array([*COL_CYAN, 0.92 * alpha], np.float32), width=3.0, gain=1.1)

        # Find current note index
        k = int(np.searchsorted(self.note_ts, t, side="right")) - 1
        if k >= 0:
            # Show recent 28 cobweb steps
            k0 = max(0, k - 28)
            cob_pts = []
            for j in range(k0, k):
                _, xa, _ = NOTES[j]
                _, xb, _ = NOTES[j + 1]
                pxa, pya = cx0 + xa * cw, cy1 - xa * cw
                pxb, pyb = cx0 + xa * cw, cy1 - xb * cw
                pxc, pyc = cx0 + xb * cw, cy1 - xb * cw
                cob_pts.append([pxa, pya])
                cob_pts.append([pxb, pyb])
                cob_pts.append([pxc, pyc])
            if len(cob_pts) >= 2:
                cob_pts = np.array(cob_pts, np.float32)
                u = np.linspace(0.0, 1.0, len(cob_pts), dtype=np.float32)
                cc = np.empty((len(cob_pts), 4), np.float32)
                cc[:, :3] = COL_GOLD * (1 - u[:, None]) + COL_WHITE * (0.35 * u[:, None])
                cc[:, 3] = (0.08 + 0.78 * (u ** 1.6)) * alpha
                g.polyline(cob_pts, cc, width=2.2, gain=1.15)
                # Leading glow dot
                age = clamp((t - NOTES[k][0]) / NOTE_DT)
                pulse = 1.0 + 0.7 * math.exp(-age * 5.0)
                g.points(cob_pts[-1:], np.array([[1.0, 0.90, 0.55, 1.3 * alpha]], np.float32),
                         size=14.0 * pulse, gain=1.3, hard=0.2)

        # Right box: Time series + musical note stars
        tx0, ty0, tw, th = 840.0, 230.0, 910.0, 560.0
        tx1, ty1 = tx0 + tw, ty0 + th
        tframe = np.array([[tx0, ty1], [tx1, ty1], [tx0, ty0], [tx0, ty1]], np.float32)
        g.lines(tframe, np.broadcast_to(np.array([0.36, 0.50, 0.72, 0.40 * alpha], np.float32), (4, 4)), width=1.6)
        # Subtle pentatonic pitch guide lines
        g_pts = []
        for s in range(1, 5):
            yy = ty1 - th * (s / 5.0)
            g_pts += [[tx0, yy], [tx1, yy]]
        g.lines(np.array(g_pts, np.float32),
                np.broadcast_to(np.array([0.28, 0.42, 0.62, 0.14 * alpha], np.float32), (len(g_pts), 4)), width=1.0)

        if k >= 0:
            win = 36
            k0 = max(0, k - win + 1)
            pts_ts, cols_ts, sz_ts = [], [], []
            for j in range(k0, k + 1):
                tj, xj, rj = NOTES[j]
                px = tx0 + ((j - k0) / max(1, win - 1)) * tw
                py = ty1 - xj * th
                pts_ts.append([px, py])
                age = max(0.0, t - tj)
                hit = math.exp(-age * 6.5)
                c = spectrum(np.array([xj]))[0]
                cols_ts.append([*(c * (0.85 + 0.5 * hit)), (0.75 + 0.5 * hit) * alpha])
                sz_ts.append(9.5 + 14.0 * hit)
            pts_ts = np.array(pts_ts, np.float32)
            cols_ts = np.array(cols_ts, np.float32)
            if len(pts_ts) >= 2:
                g.polyline(pts_ts, np.column_stack([cols_ts[:, :3], cols_ts[:, 3] * 0.42]), width=2.2, gain=1.0)
            g.points(pts_ts, cols_ts, size=1.0, sizes=np.array(sz_ts, np.float32), gain=1.25, hard=0.15)

    def draw_hdr(self, g: GFX, t: float):
        M = MARKS
        draw_starfield(g, t, alpha=0.8)

        # Part 1: Sonification (cobweb + notes)
        son_a = ramp(t, M["listen"] + 0.4, M["r_stable"] + 0.6) * (1.0 - ramp(t, M["sweep"] - 0.5, M["sweep"] + 0.5))
        self._draw_sonification(g, t, son_a)

        # Part 2: Full-screen GPU bifurcation diagram
        if t >= M["sweep"] - 0.3:
            bif_a = ramp(t, M["sweep"] - 0.2, M["sweep"] + 0.6)
            view = bif_view(t)
            r0, r1, x0, x1 = view
            reveal = lerp(R_SWEEP0, R_SWEEP1 + 0.05, sweep_progress(t)) if t < M["window"] else 4.05
            # Keep visual brightness consistent across deep zooms
            zoom_factor = clamp((r1 - r0) / 1.2, 0.015, 2.5)
            k_den = lerp(0.18, 0.55, clamp(1.0 - zoom_factor))
            self.clouds.render(g, view, BIF_RECT, LB_PARAM, warp=0.0, reveal=reveal, gain=1.32 * bif_a, k=k_den)

            # Axes frame
            bx0, by0, bx1, by1 = BIF_RECT
            ax = np.array([[bx0, by1], [bx1, by1], [bx0, by0], [bx0, by1]], np.float32)
            g.lines(ax, np.broadcast_to(np.array([0.42, 0.56, 0.78, 0.38 * bif_a], np.float32), (4, 4)), width=1.5)

            # Sweep laser line & live note sparks during sweep
            if M["sweep"] <= t < M["window"] + 0.2:
                sw_a = (1.0 - ramp(t, M["window"] - 0.5, M["window"] + 0.1)) * bif_a
                rcur = lerp(R_SWEEP0, R_SWEEP1, sweep_progress(t))
                sx = lerp(bx0, bx1, (rcur - r0) / (r1 - r0))
                g.lines(np.array([[sx, by0], [sx, by1]], np.float32),
                        np.array([[1.0, 0.85, 0.45, 0.65 * sw_a]] * 2, np.float32), width=2.4, gain=1.25)

            # Period-3 Window highlight box
            win_a = ramp(t, M["window"] + 0.6, M["window"] + 1.5) * (1.0 - ramp(t, M["selfsim"] + 0.4, M["selfsim"] + 1.2))
            if win_a > 0.01:
                wx0 = lerp(bx0, bx1, (3.8284 - r0) / (r1 - r0))
                wx1 = lerp(bx0, bx1, (3.8568 - r0) / (r1 - r0))
                g.dashed([wx0, by0], [wx0, by1], [*COL_GOLD, 0.75 * win_a], width=1.8, dash=10, gap=8)
                g.dashed([wx1, by0], [wx1, by1], [*COL_GOLD, 0.75 * win_a], width=1.8, dash=10, gap=8)

            # Feigenbaum vertical guides & spacing brackets
            feig_a = ramp(t, M["feigenbaum"] + 1.6, M["feigenbaum"] + 2.8) * (1.0 - ramp(t, M["scene:mandel"] - 0.8, M["scene:mandel"]))
            if feig_a > 0.01:
                for i, rf in enumerate(FEIG_R[:4]):
                    fx = lerp(bx0, bx1, (rf - r0) / (r1 - r0))
                    if bx0 <= fx <= bx1:
                        la = feig_a * ramp(t, M["feigenbaum"] + 1.6 + i * 0.35, M["feigenbaum"] + 2.2 + i * 0.35)
                        g.dashed([fx, by0 + 40], [fx, by1], [*COL_GOLD, 0.8 * la], width=1.8, dash=9, gap=7)
                # Horizontal dimension bars showing d1, d2
                if t > M["feigenbaum"] + 2.4:
                    ba = feig_a * ramp(t, M["feigenbaum"] + 2.4, M["feigenbaum"] + 3.2)
                    for (ra, rb, yy, col) in [(FEIG_R[0], FEIG_R[1], by0 + 70, COL_CYAN),
                                              (FEIG_R[1], FEIG_R[2], by0 + 115, COL_GOLD),
                                              (FEIG_R[2], FEIG_R[3], by0 + 160, COL_ROSE)]:
                        xa = lerp(bx0, bx1, (ra - r0) / (r1 - r0))
                        xb = lerp(bx0, bx1, (rb - r0) / (r1 - r0))
                        g.lines(np.array([[xa, yy], [xb, yy]], np.float32),
                                np.array([[*col, 0.92 * ba]] * 2, np.float32), width=3.0, gain=1.15)

    def post_params(self, t: float):
        s0, s1 = scene_range("logistic")
        # Seamless handoff into mandel scene (no fade to black at s1!)
        fade = ramp(t, s0, s0 + 0.7)
        return dict(exposure=1.08, bloom=0.58, vignette=0.48, fade=fade)

    def draw_overlay(self, g: GFX, t: float):
        M = MARKS
        s0, s1 = scene_range("logistic")
        ha = ramp(t, s0 + 0.4, s0 + 1.2)
        draw_act_header(g, "ACT II · ORDER INTO CHAOS", "逻辑斯蒂映射与分岔", ha)

        # Formula intro -> moves gracefully to top-right, then exits before Period-3 window badge
        f_in = ramp(t, M["formula"], M["formula"] + 0.7)
        f_out = 1.0 - ramp(t, M["window"] - 0.5, M["window"] + 0.3)
        fa = f_in * f_out
        if fa > 0.01:
            settle = smoother(ramp(t, M["listen"] - 0.2, M["listen"] + 1.2))
            fx = lerp(W / 2, 1610.0, settle)
            fy = lerp(H / 2 - 40, 88.0, settle)
            sc = lerp(1.25, 0.62, settle)
            g.math("log_eq", ["x", ("_", "n+1"), " = rx", ("_", "n"), "(1 − x", ("_", "n"), ")"],
                   fx, fy, size=72, color=TXT_WHITE, alpha=fa, anchor=(0.5, 0.5), scale=sc, glow=0.18 * (1 - settle))
            lbl_a = fa * (1.0 - settle) * ramp(t, M["formula"] + 1.4, M["formula"] + 2.2)
            if lbl_a > 0.01:
                g.text("x(n) : 第 n 年的种群数量        r : 繁殖率", W / 2, H / 2 + 84,
                       size=28, path=F_SANS, color=TXT_GOLD, alpha=lbl_a, spacing=1.5)

        # Sonification HUD
        son_a = ramp(t, M["r_stable"] - 0.3, M["r_stable"] + 0.5) * (1.0 - ramp(t, M["sweep"] - 0.5, M["sweep"] + 0.3))
        if son_a > 0.01:
            r = r_of(t)
            if r < 3.0:
                regime, rcol = "PERIOD 1 · 稳定平衡", TXT_CYAN
            elif r < 3.449:
                regime, rcol = "PERIOD 2 · 二周期振荡", TXT_GOLD
            elif r < 3.544:
                regime, rcol = "PERIOD 4 · 四周期倍增", TXT_GOLD
            elif r < 3.5699:
                regime, rcol = "PERIOD 8 → 16 · 倍周期级联", (255, 162, 192)
            else:
                regime, rcol = "CHAOS · 混沌降临", (255, 148, 178)
            g.text(f"r = {r:.3f}", 180, 175, size=44, path=F_MONO, color=rcol,
                   alpha=son_a, anchor=(0.0, 0.5), glow=0.25)
            g.text(regime, 460, 178, size=28, path=F_SANS, color=rcol,
                   alpha=son_a, anchor=(0.0, 0.5), weight=500, spacing=1.5)
            g.text("COBWEB ITERATION", 180, 822, size=16, path=F_MONO, color=TXT_MUTED,
                   alpha=son_a * 0.85, anchor=(0.0, 0.5), spacing=2.0)
            g.text("POPULATION  x(n)  →  PENTATONIC PITCH", 840, 822, size=16, path=F_MONO, color=TXT_MUTED,
                   alpha=son_a * 0.85, anchor=(0.0, 0.5), spacing=2.0)

        # Bifurcation axis labels
        if t >= M["sweep"]:
            ba = ramp(t, M["sweep"], M["sweep"] + 0.8)
            r0, r1, x0, x1 = bif_view(t)
            bx0, by0, bx1, by1 = BIF_RECT
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                rv = lerp(r0, r1, frac)
                g.text(f"{rv:.3f}" if (r1 - r0) < 0.2 else f"{rv:.2f}",
                       lerp(bx0, bx1, frac), by1 + 28, size=18, path=F_MONO, color=TXT_MUTED,
                       alpha=ba * 0.85, anchor=(0.5, 0.5))
            g.text("r", bx1 + 26, by1, size=24, path=F_LATIN_I, color=TXT_SOFT, alpha=ba * 0.9)
            g.text("x", bx0 - 28, by0, size=24, path=F_LATIN_I, color=TXT_SOFT, alpha=ba * 0.9)

            # Period-3 window badge
            win_a = ramp(t, M["window"] + 1.0, M["window"] + 1.8) * (1.0 - ramp(t, M["selfsim"] + 0.5, M["selfsim"] + 1.2))
            if win_a > 0.01:
                g.text("PERIOD-3 WINDOW   r ≈ 3.8284", 1765, 92, size=24, path=F_MONO,
                       color=TXT_GOLD, alpha=win_a, anchor=(1.0, 0.5), glow=0.25)

            # Self-similarity badge
            ss_a = ramp(t, M["selfsim"] + 1.6, M["selfsim"] + 2.4) * (1.0 - ramp(t, M["feigenbaum"] - 0.5, M["feigenbaum"] + 0.2))
            if ss_a > 0.01:
                g.text("SELF-SIMILARITY · 局部即整体", 1765, 92, size=26, path=F_SANS,
                       color=TXT_CYAN, alpha=ss_a, anchor=(1.0, 0.5), glow=0.25)

            # Feigenbaum constant reveal
            feig_a = ramp(t, M["feigenbaum"] + 2.2, M["feigenbaum"] + 3.2) * (1.0 - ramp(t, s1 - 0.9, s1 - 0.1))
            if feig_a > 0.01:
                g.text("FEIGENBAUM CONSTANT", 1770, 52, size=15, path=F_MONO,
                       color=TXT_MUTED, alpha=feig_a * 0.85, anchor=(1.0, 0.5), spacing=2.4)
                g.math("feig", ["δ = ", ("frac", "d₁", "d₂"), " → 4.6692016…"],
                       1770, 108, size=44, color=TXT_GOLD, alpha=feig_a, anchor=(1.0, 0.5), glow=0.25)
                # Label r1..r4 cleanly below the horizontal spacing bars
                for i, rf in enumerate(FEIG_R[:4]):
                    fx = lerp(bx0, bx1, (rf - r0) / (r1 - r0))
                    if bx0 + 20 <= fx <= bx1 - 20:
                        g.text(f"r{i+1}", fx, by1 - 24, size=20, path=F_LATIN_I, color=TXT_GOLD, alpha=feig_a * 0.92)


# ==============================================================================
# SCENE 4: MANDELBROT ALIGNMENT + 19.5 BILLION-X DEEP DIVE
# ==============================================================================
class MandelbrotScene:
    def __init__(self, g: GFX, clouds: BifurcationClouds):
        self.clouds = clouds
        # Build exact float64 reference orbit for MB_NUCLEUS (period 741)
        orb = np.zeros(MB_PERIOD + 1, np.complex128)
        z = 0j
        for i in range(1, MB_PERIOD + 1):
            z = z * z + MB_NUCLEUS
            orb[i] = z
        orb[MB_PERIOD] = 0j  # exact nucleus closure
        g.set_reference(orb)

    def render_fractal(self, g: GFX, view, alpha: float, t: float, ss: int = 2,
                       mask_y: float = 0.0, mask_soft: float = 0.0, glow: float = 1.0):
        if alpha <= 0.005:
            return
        mag = magnification(view)
        # Adaptive iteration budget: crisp at all scales up to 2e10x
        logm = max(0.0, math.log10(max(mag, 1.0)))
        maxit = int(320 + 220 * logm + 42 * (logm ** 1.8))
        maxit = min(maxit, 4800)
        g.mandel(view, MB_NUCLEUS, maxit=maxit, alpha=alpha, phase=0.04 * t,
                 ss=ss, mask_y=mask_y, mask_soft=mask_soft, glow=glow)

    def draw_hdr(self, g: GFX, t: float):
        M = MARKS
        w = warp_amount(t)
        view_b = bif_view(t)

        # 1) Bifurcation cloud warping from full screen -> top half aligned with real axis
        bif_fade = 1.0 - ramp(t, M["dive"], M["dive"] + 1.4)
        if bif_fade > 0.01:
            self.clouds.render(g, view_b, BIF_RECT, LB_PARAM, warp=w, reveal=4.05,
                               gain=1.28 * bif_fade, k=0.22)

        # 2) Mandelbrot set fades in below, then expands full-screen and dives!
        if t >= M["mandel_in"] - 0.2:
            m_in = ramp(t, M["mandel_in"], M["mandel_in"] + 1.5)
            full_mode = smoother(ramp(t, M["dive"], DIVE_T0))
            mview = mandel_view(t)
            # In split mode, gently keep top above y_screen=415 (GL y=665) masked out,
            #Wait: in GL coords (bottom=0, top=1080), real axis is at screen y=640 -> GL y=440.
            # Mandelbrot spans vertically ~380px above & below axis, so top edge is near screen y=260 (GL y=820).
            # In split mode, fade above screen y=450 (GL y=630) or just render cleanly below bifurcation!
            # Actually the bifurcation is centered at screen y=345 (height +-145 -> screen y 200..490).
            # Mandelbrot real axis is at screen y=640, main bulb top is at imag=0.65 -> 0.65/0.00198 = 328px above -> screen y=312!
            # Let's fade Mandelbrot's upper glow smoothly only if needed, OR let it shine subtly in split layout!
            # Wait: let's check GL y of screen y=460 -> GL y = 620. If mask_soft=0, full Mandelbrot is visible!
            # Better: in split layout, show the full Mandelbrot cleanly (it looks awesome when bifurcation sits right above it!),
            # just use a slightly tighter bifurcation y-center (240, zscale 115) so zero overlap!
            self.render_fractal(g, mview, alpha=m_in, t=t, ss=2, glow=lerp(0.95, 1.20, full_mode))

        # 3) Vertical alignment guides connecting bifurcation points <-> Mandelbrot bulbs
        g_in = ramp(t, M["guides"], M["guides"] + 0.9) * (1.0 - ramp(t, M["dive"], M["dive"] + 1.0))
        if g_in > 0.01:
            # c values of period-doubling boundaries
            for i, (cv, col) in enumerate([(-0.75, COL_CYAN), (-1.25, COL_ICE), (-1.3681, COL_ICE), (-1.401155, COL_GOLD)]):
                ga = g_in * ramp(t, M["guides"] + i * 0.35, M["guides"] + 0.75 + i * 0.35)
                sx = W * 0.5 + (cv - LAYOUT_B_CRE) / LAYOUT_B_SCALE
                g.dashed([sx, 145.0], [sx, LAYOUT_B_AXIS_Y + 120.0], [*col, 0.78 * ga], width=1.8, dash=9, gap=7, gain=1.15)
                g.points(np.array([[sx, LAYOUT_B_AXIS_Y]], np.float32),
                         np.array([[*col, 1.15 * ga]], np.float32), size=11.0, gain=1.2)

        # 4) Period-3 mini-Mandelbrot golden beam (c = -1.7548777)
        g3_a = ramp(t, M["guide3"], M["guide3"] + 0.8) * (1.0 - ramp(t, M["dive"], M["dive"] + 0.9))
        if g3_a > 0.01:
            c3 = -1.7548777
            sx = W * 0.5 + (c3 - LAYOUT_B_CRE) / LAYOUT_B_SCALE
            g.lines(np.array([[sx, 140.0], [sx, LAYOUT_B_AXIS_Y + 120.0]], np.float32),
                    np.array([[*COL_GOLD, 0.90 * g3_a]] * 2, np.float32), width=2.4, gain=1.3)
            # Pulsing ring around the needle mini-Mandelbrot
            rad = 26.0 + 4.0 * math.sin(t * 4.5)
            ang = np.linspace(0, 2 * math.pi, 48, dtype=np.float32)
            ring = np.column_stack([sx + rad * np.cos(ang), LAYOUT_B_AXIS_Y + rad * np.sin(ang)])
            g.polyline(ring, np.array([*COL_GOLD, 0.95 * g3_a], np.float32), width=2.4, gain=1.25)

    def post_params(self, t: float):
        ds = dive_s(t)
        return dict(
            exposure=lerp(1.06, 1.15, ds),
            bloom=lerp(0.42, 0.40, ds),
            vignette=lerp(0.46, 0.62, ds),
            thresh=0.78,
            fade=1.0,
        )

    def draw_overlay(self, g: GFX, t: float):
        M = MARKS
        s0, s1 = scene_range("mandel")
        ha = ramp(t, s0 + 0.2, s0 + 1.0) * (1.0 - ramp(t, M["dive"] + 1.5, M["dive"] + 2.6))
        draw_act_header(g, "ACT III · THE HIDDEN UNITY", "分岔图与曼德博集合", ha)

        # Complex formula z_{n+1} = z_n^2 + c
        eq_a = ramp(t, M["mandel_in"], M["mandel_in"] + 0.8) * (1.0 - ramp(t, M["dive"] + 0.8, M["dive"] + 1.8))
        if eq_a > 0.01:
            g.math("mandel_eq", ["z", ("_", "n+1"), " = z", ("_", "n"), ("^", "2"), " + c"],
                   1770, 96, size=50, color=TXT_WHITE, alpha=eq_a, anchor=(1.0, 0.5), glow=0.22)

        # Period-3 alignment callout
        g3_a = ramp(t, M["guide3"] + 0.4, M["guide3"] + 1.2) * (1.0 - ramp(t, M["dive"], M["dive"] + 0.8))
        if g3_a > 0.01:
            c3 = -1.7548777
            sx = W * 0.5 + (c3 - LAYOUT_B_CRE) / LAYOUT_B_SCALE
            g.text("Period-3 窗口", sx + 18, 170, size=22, path=F_SANS, color=TXT_GOLD, alpha=g3_a, anchor=(0.0, 0.5))
            g.text("Mini-Mandelbrot", sx + 18, LAYOUT_B_AXIS_Y + 56, size=20, path=F_MONO, color=TXT_GOLD, alpha=g3_a, anchor=(0.0, 0.5))

        # Deep Dive Telemetry HUD (Magnification + Coordinates)
        dive_hud = ramp(t, DIVE_T0 + 0.4, DIVE_T0 + 1.4)
        if dive_hud > 0.01:
            mv = mandel_view(t)
            mag = magnification(mv)
            exp10 = int(math.floor(math.log10(max(mag, 1.0))))
            mant = mag / (10.0 ** exp10)
            mag_str = f"× {mag:,.1f}" if mag < 1e4 else f"× {mant:.2f} × 10^{exp10}"
            # Convert ^digits to unicode superscript for clean display
            sup = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
            if "^" in mag_str:
                head, pw = mag_str.split("^")
                mag_str = head + pw.translate(sup)

            g.text("MAGNIFICATION", 1830, 68, size=15, path=F_MONO, color=TXT_WHITE,
                   alpha=dive_hud * 0.90, anchor=(1.0, 0.5), spacing=2.4, shadow=0.95)
            g.text(mag_str, 1830, 110, size=38, path=F_MONO, color=TXT_GOLD if mag > 1e9 else TXT_WHITE,
                   alpha=dive_hud, anchor=(1.0, 0.5), glow=0.25 if mag > 1e9 else 0.10, shadow=0.95)
            # Subtle coordinates top-left
            c = mv[0]
            g.text(f"Re  {c.real:+.13f}", 80, 68, size=18, path=F_MONO, color=TXT_WHITE,
                   alpha=dive_hud * 0.88, anchor=(0.0, 0.5), shadow=0.95)
            g.text(f"Im  {c.imag:+.13f} i", 80, 98, size=18, path=F_MONO, color=TXT_WHITE,
                   alpha=dive_hud * 0.88, anchor=(0.0, 0.5), shadow=0.95)

            # Arrival highlight when hitting the 10-billion-x minibrot
            arr_a = ramp(t, M["deep"] + 0.3, M["deep"] + 1.3) * (1.0 - ramp(t, s1 - 0.8, s1))
            if arr_a > 0.01:
                g.text("PERIOD-741 MINIBROT · 10,500,000,000×", 1830, 156, size=17, path=F_MONO,
                       color=TXT_CYAN, alpha=arr_a, anchor=(1.0, 0.5), spacing=1.8, shadow=0.95)


# ==============================================================================
# SCENE 5: OUTRO (ZOOM OUT -> PENDULUM ECHO -> BUTTERFLY -> ENDCARD)
# ==============================================================================
class OutroScene:
    def __init__(self, pend: PendulumScene, lorenz: LorenzScene, mandel: MandelbrotScene):
        self.pend = pend
        self.lorenz = lorenz
        self.mandel = mandel
        self.last_acc_t = -1.0

    def draw_hdr(self, g: GFX, t: float):
        M = MARKS
        # 1) Rapid fly-out from 19.5 billion-x back to full Mandelbrot
        m_a = 1.0 - ramp(t, M["outro_pend"] - 0.6, M["outro_pend"] + 0.8)
        if m_a > 0.01:
            mv = mandel_view(t)
            self.mandel.render_fractal(g, mv, alpha=m_a, t=t, ss=2, glow=1.08)

        draw_starfield(g, t, alpha=0.9)

        # 2) Double pendulum bloom echo
        p_a = ramp(t, M["outro_pend"] - 0.4, M["outro_pend"] + 0.6) * (1.0 - ramp(t, M["outro_fly"] - 0.3, M["outro_fly"] + 1.1))
        if p_a > 0.01:
            if abs(t - self.last_acc_t) > 0.25:
                g.acc_reset()
            self.last_acc_t = t
            st = pend_outro_sim_time(t)
            self.pend.render_pendulums(g, st, pivot=(960.0, 455.0), L=235.0,
                                       dim=p_a * 0.95, show_trails=True, trail_decay=0.91)

        # 3) Lorenz butterfly gently flapping into the endcard
        f_a = ramp(t, M["outro_fly"] - 0.5, M["outro_fly"] + 1.2)
        if f_a > 0.01:
            ec_dim = 1.0 - 0.72 * ramp(t, M["endcard"] - 0.3, M["endcard"] + 1.2)
            t_fly = max(0.0, t - M["outro_fly"] + 6.0)
            dist = lerp(66.0, 74.0, ramp(t, M["endcard"], M["end"]))
            self.lorenz.draw_butterfly(g, t_fly, alpha=f_a * ec_dim, dist=dist,
                                       sweep=0.35, az0=-0.78, ribbon_frac=1.0, show_cloud=True)

    def post_params(self, t: float):
        fade_out = 1.0 - ramp(t, MARKS["end"] - 1.6, MARKS["end"] - 0.1)
        return dict(exposure=1.06, bloom=0.72, vignette=0.60, fade=fade_out)

    def draw_overlay(self, g: GFX, t: float):
        M = MARKS
        # Subtle magnification counter flying back down during fly-out
        if t < M["outro_pend"] + 0.2:
            ma = 1.0 - ramp(t, M["outro_pend"] - 0.8, M["outro_pend"] + 0.1)
            mag = magnification(mandel_view(t))
            exp10 = int(math.floor(math.log10(max(mag, 1.0))))
            mant = mag / (10.0 ** exp10)
            sup = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
            s = f"× {mag:,.1f}" if mag < 1e4 else f"× {mant:.2f} × 10" + str(exp10).translate(sup)
            g.text(s, 1830, 100, size=34, path=F_MONO, color=TXT_SOFT, alpha=ma * 0.85, anchor=(1.0, 0.5))

        # Cinematic Endcard
        ec_a = ramp(t, M["endcard"] + 0.3, M["endcard"] + 1.5) * (1.0 - ramp(t, M["end"] - 1.6, M["end"] - 0.2))
        if ec_a > 0.01:
            lw = 380.0 * smoother(ramp(t, M["endcard"] + 0.5, M["endcard"] + 1.6))
            g.text("差之毫厘 · 混沌的形状", W / 2, H / 2 - 96, size=74, path=F_SERIF, color=TXT_WHITE,
                   alpha=ec_a, weight=700, spacing=12.0, shadow=0.85, glow=0.20)
            g.overlay_lines(np.array([[W / 2 - lw, H / 2 - 22], [W / 2 + lw, H / 2 - 22]], np.float32),
                            np.array([[1.0, 0.80, 0.42, 0.85 * ec_a]] * 2, np.float32), width=2.0)
            g.text("THE SHAPE OF CHAOS", W / 2, H / 2 + 24, size=22, path=F_MONO, color=TXT_GOLD,
                   alpha=ec_a * 0.90, spacing=8.0)
            g.text("100% Pure Code · Python + ModernGL 4.3 HDR + Real-Time Physics & Audio Synthesis",
                   W / 2, H / 2 + 96, size=21, path=F_MONO, color=TXT_WHITE, alpha=ec_a * 0.88, spacing=1.0, shadow=0.9)
            g.text("感谢观看 · 欢迎 点赞  投币  收藏", W / 2, H / 2 + 168, size=28, path=F_SANS,
                   color=TXT_CYAN, alpha=ec_a * 0.96, weight=500, spacing=3.0, shadow=0.92)


# ==============================================================================
# DIRECTOR (DISPATCHES SCENES + GLOBAL SUBTITLES)
# ==============================================================================
class Director:
    def __init__(self, g: GFX):
        self.g = g
        self.clouds = BifurcationClouds(g)
        self.pend = PendulumScene()
        self.lorenz = LorenzScene()
        self.logistic = LogisticScene(self.clouds)
        self.mandel = MandelbrotScene(g, self.clouds)
        self.outro = OutroScene(self.pend, self.lorenz, self.mandel)
        self.scenes = {
            "pendulum": self.pend,
            "lorenz": self.lorenz,
            "logistic": self.logistic,
            "mandel": self.mandel,
            "outro": self.outro,
        }

    def active_name(self, t: float) -> str:
        M = MARKS
        if t < M["scene:lorenz"]:
            return "pendulum"
        if t < M["scene:logistic"]:
            return "lorenz"
        if t < M["scene:mandel"]:
            return "logistic"
        if t < M["scene:outro"]:
            return "mandel"
        return "outro"

    def render_frame(self, t: float, frame_idx: int = 0) -> bytes:
        g = self.g
        name = self.active_name(t)
        sc = self.scenes[name]

        # Subtle background color shift per act
        bgs = {
            "pendulum": ((0.008, 0.011, 0.022), (0.022, 0.032, 0.062)),
            "lorenz":   ((0.008, 0.012, 0.024), (0.024, 0.034, 0.066)),
            "logistic": ((0.007, 0.011, 0.022), (0.020, 0.030, 0.058)),
            "mandel":   ((0.005, 0.008, 0.018), (0.016, 0.024, 0.048)),
            "outro":    ((0.006, 0.009, 0.020), (0.020, 0.028, 0.056)),
        }
        g.begin_scene(bg=bgs[name], bg_amt=1.0, t=t)
        sc.draw_hdr(g, t)

        pp = sc.post_params(t)
        g.post(
            exposure=pp.get("exposure", 1.05),
            bloom=pp.get("bloom", 0.65),
            vignette=pp.get("vignette", 0.55),
            grain=pp.get("grain", 0.024),
            fade=pp.get("fade", 1.0),
            chroma=pp.get("chroma", 0.0),
            flash=pp.get("flash", 0.0),
            seed=(frame_idx % 997) * 0.137,
            thresh=pp.get("thresh", 0.6),
        )

        sc.draw_overlay(g, t)
        draw_subtitle(g, t)
        return g.finish()
