"""Numerical simulations shared by the renderer and the audio engine."""

import numpy as np

G = 9.81


# ------------------------------------------------------------------ double pendulum
def pend_deriv(s):
    t1, t2, w1, w2 = s
    d = t1 - t2
    sd, cd = np.sin(d), np.cos(d)
    den = 2.0 - np.cos(2 * d)
    a1 = (-G * 2 * np.sin(t1) - G * np.sin(t1 - 2 * t2) - 2 * sd * (w2 * w2 + w1 * w1 * cd)) / den
    a2 = (2 * sd * (w1 * w1 * 2 + G * 2 * np.cos(t1) + w2 * w2 * cd)) / den
    return np.stack([w1, w2, a1, a2])


def pend_step(s, dt):
    k1 = pend_deriv(s)
    k2 = pend_deriv(s + 0.5 * dt * k1)
    k3 = pend_deriv(s + 0.5 * dt * k2)
    k4 = pend_deriv(s + dt * k3)
    return s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


PEND_N = 10000
PEND_T1 = 2.05
PEND_T2 = 2.55
PEND_SPREAD = 1e-9


def pend_init(n=PEND_N, spread=PEND_SPREAD):
    s = np.zeros((4, n))
    s[0] = PEND_T1
    s[1] = PEND_T2 + (np.arange(n) / (n - 1) - 0.5) * spread
    return s


def pend_record(seconds, fps=60, sub=12, n=PEND_N, spread=PEND_SPREAD):
    """Return float32 array [frames, 2, n] of (theta1, theta2) sampled at fps."""
    s = pend_init(n, spread)
    frames = int(seconds * fps) + 1
    out = np.zeros((frames, 2, n), np.float32)
    dt = 1.0 / (fps * sub)
    for f in range(frames):
        out[f] = s[:2]
        for _ in range(sub):
            s = pend_step(s, dt)
    return out


# ------------------------------------------------------------------ lorenz
SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0


def lorenz_deriv(p):
    x, y, z = p
    return np.stack([SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z])


def lorenz_step(p, dt):
    k1 = lorenz_deriv(p)
    k2 = lorenz_deriv(p + 0.5 * dt * k1)
    k3 = lorenz_deriv(p + 0.5 * dt * k2)
    k4 = lorenz_deriv(p + dt * k3)
    return p + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


# ------------------------------------------------------------------ logistic map
def logistic_orbit(r, x0=0.2, n=64, skip=0):
    x = x0
    for _ in range(skip):
        x = r * x * (1 - x)
    out = []
    for _ in range(n):
        out.append(x)
        x = r * x * (1 - x)
    return np.array(out)


def bifurcation_cloud(r0, r1, x0, x1, cols=2400, samples=700, skip=600, seeds=3, rng=None):
    """Points (r, x) of the logistic attractor within the window."""
    rng = rng or np.random.default_rng(1)
    r = np.repeat(np.linspace(r0, r1, cols), seeds)
    r = np.clip(r + (rng.random(r.shape) - 0.5) * (r1 - r0) / cols, 0.0, 3.999999)
    x = rng.random(r.shape) * 0.8 + 0.1
    for _ in range(skip):
        x = r * x * (1 - x)
    rs, xs = [], []
    for _ in range(samples):
        x = r * x * (1 - x)
        m = (x >= x0) & (x <= x1)
        rs.append(r[m])
        xs.append(x[m])
    return np.concatenate(rs).astype(np.float32), np.concatenate(xs).astype(np.float32)


# ------------------------------------------------------------------ mandelbrot helpers
def find_nucleus(c0, period, iters=60):
    c = c0
    for _ in range(iters):
        z, dz = 0j, 0j
        for _ in range(period):
            dz = 2 * z * dz + 1
            z = z * z + c
        if dz == 0:
            break
        step = z / dz
        c -= step
        if abs(step) < 1e-17:
            break
    return c


def nucleus_size(c, period):
    z, l, b = 0j, 1 + 0j, 1 + 0j
    for _ in range(1, period):
        z = z * z + c
        l = 2 * z * l
        b = b + 1 / l
    return abs(1 / (b * l * l))


def atom_periods(c, maxit=5000):
    """Periods where |z_n| reaches a new minimum (candidate nearby nuclei)."""
    z, best, out = 0j, 1e9, []
    for n in range(1, maxit):
        z = z * z + c
        a = abs(z)
        if a < best:
            best = a
            out.append(n)
        if a > 2:
            break
    return out
