"""Full 48 kHz stereo audio engine for '差之毫厘：混沌的形状'.

Mixes:
  1. Edge-TTS narration placed on exact timeline.CUES (with gentle EQ/compression)
  2. Original ambient/neo-classical score in D minor / D Dorian (sidechain-ducked by voice)
  3. Real-time physical sound design:
     - Pendulum tension heartbeat & burst sub-impact + shimmer
     - Lorenz bloom swells
     - Logistic map sonification (256 true iterated notes from events.NOTES)
     - Mandelbrot guide chimes, deep-dive propulsion & 19.5B-x arrival chord
"""

import math
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

from events import DIVE_T0, DIVE_T1, NOTES, clamp, note_freq, note_index, ramp, smoother
from timeline import CUES, DURATION, MARKS, SR

ROOT = Path(__file__).parent
NAR_DIR = ROOT / "narration"
OUT_WAV = ROOT / "soundtrack.wav"

N = int(round((DURATION + 0.5) * SR))


def midi_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def add_stereo(buf: np.ndarray, t0: float, sig: np.ndarray, pan: float = 0.0, gain: float = 1.0):
    """Add mono (L,) or stereo (L,2) signal into buf at t0 seconds."""
    i0 = int(round(t0 * SR))
    if i0 >= len(buf):
        return
    if i0 < 0:
        sig = sig[-i0:]
        i0 = 0
    n = min(len(sig), len(buf) - i0)
    if n <= 0:
        return
    if sig.ndim == 1:
        ang = (clamp(pan, -1.0, 1.0) * 0.5 + 0.5) * (math.pi * 0.5)
        buf[i0:i0 + n, 0] += sig[:n] * (math.cos(ang) * gain)
        buf[i0:i0 + n, 1] += sig[:n] * (math.sin(ang) * gain)
    else:
        buf[i0:i0 + n] += sig[:n] * gain


def lp(x: np.ndarray, cutoff: float, order: int = 3) -> np.ndarray:
    sos = butter(order, min(cutoff, SR * 0.45), btype="low", fs=SR, output="sos")
    return sosfilt(sos, x, axis=0)


def hp(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    sos = butter(order, cutoff, btype="high", fs=SR, output="sos")
    return sosfilt(sos, x, axis=0)


def make_reverb_ir(rt60: float = 2.4) -> np.ndarray:
    """Lush stereo algorithmic hall IR."""
    rng = np.random.default_rng(777)
    L = int(rt60 * SR)
    t = np.arange(L, dtype=np.float32) / SR
    env = np.exp(-6.9 * t / rt60) * (1.0 - np.exp(-t / 0.025))
    ir = rng.normal(0.0, 1.0, (L, 2)).astype(np.float32) * env[:, None]
    ir = lp(ir, 5200.0, order=2)
    ir = hp(ir, 110.0, order=2)
    # Early reflections
    for delay_ms, gL, gR in [(17, 0.35, 0.15), (29, 0.18, 0.32), (43, 0.25, 0.22), (67, 0.16, 0.19)]:
        idx = int(delay_ms * 0.001 * SR)
        ir[idx, 0] += gL
        ir[idx, 1] += gR
    ir /= np.sqrt(np.sum(ir ** 2, axis=0, keepdims=True)) + 1e-8
    return ir


def synth_pad_chord(midis, dur: float, attack: float = 1.6, release: float = 2.2, bright: float = 1400.0) -> np.ndarray:
    """Warm stereo analog-string pad chord."""
    L = int(round((dur + release) * SR))
    t = np.arange(L, dtype=np.float32) / SR
    out = np.zeros((L, 2), dtype=np.float32)
    for idx, m in enumerate(midis):
        f0 = midi_hz(m)
        # 3 detuned voices per note spread across stereo field
        for det, pan in [(-0.0035, -0.55), (0.0, 0.0), (0.0038, 0.55)]:
            f = f0 * (1.0 + det)
            ph = 2.0 * np.pi * f * t + (idx * 1.37 + pan)
            # Warm triangle-sine-saw blend
            w = (0.62 * np.sin(ph)
                 + 0.24 * np.sin(2.0 * ph)
                 + 0.10 * np.sin(3.0 * ph)
                 + 0.04 * np.sin(4.0 * ph))
            ang = (pan * 0.5 + 0.5) * (math.pi * 0.5)
            out[:, 0] += w * math.cos(ang)
            out[:, 1] += w * math.sin(ang)
    out /= max(1.0, len(midis) * 1.55)
    # Smooth ASR envelope
    env = np.ones(L, dtype=np.float32)
    na = min(L, int(attack * SR))
    if na > 0:
        env[:na] = 0.5 - 0.5 * np.cos(np.pi * np.arange(na) / na)
    nr = min(L, int(release * SR))
    if nr > 0:
        env[L - nr:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(nr) / nr)
    # Gentle breathing LFO
    env *= 0.88 + 0.12 * np.sin(2.0 * np.pi * 0.17 * t)
    out *= env[:, None]
    return lp(out, bright, order=2).astype(np.float32)


def synth_felt_note(hz: float, dur: float = 1.8, vel: float = 1.0) -> np.ndarray:
    """Soft felt-piano / celesta pluck."""
    L = int(round(dur * SR))
    t = np.arange(L, dtype=np.float32) / SR
    att = 1.0 - np.exp(-t / 0.006)
    s = (0.72 * np.sin(2 * np.pi * hz * t) * np.exp(-t * 2.1)
         + 0.22 * np.sin(2 * np.pi * 2 * hz * t) * np.exp(-t * 4.2)
         + 0.07 * np.sin(2 * np.pi * 3 * hz * t) * np.exp(-t * 8.5)
         + 0.025 * np.sin(2 * np.pi * 4.01 * hz * t) * np.exp(-t * 14.0))
    return (s * att * vel).astype(np.float32)


def synth_marimba_note(hz: float, dur: float = 0.42, vel: float = 1.0) -> np.ndarray:
    """Crisp crystalline marimba-kalimba tone for logistic map sonification."""
    L = int(round(dur * SR))
    t = np.arange(L, dtype=np.float32) / SR
    att = 1.0 - np.exp(-t / 0.0025)
    # Mallet transient + harmonic body (fundamental + octave + 4th overtone)
    s = (0.76 * np.sin(2 * np.pi * hz * t) * np.exp(-t * 8.5)
         + 0.20 * np.sin(2 * np.pi * 2.0 * hz * t) * np.exp(-t * 16.0)
         + 0.09 * np.sin(2 * np.pi * 3.98 * hz * t) * np.exp(-t * 32.0))
    # Subtle soft click
    click = np.sin(2 * np.pi * (hz * 5.2) * t) * np.exp(-t * 140.0) * 0.06
    return ((s + click) * att * vel).astype(np.float32)


def synth_sub_boom(dur: float = 3.2) -> np.ndarray:
    """Cinematic deep sub-bass drop + warm shimmer burst."""
    L = int(round(dur * SR))
    t = np.arange(L, dtype=np.float32) / SR
    # Pitch drop 92 Hz -> 34 Hz
    f = 34.0 + 58.0 * np.exp(-t * 4.5)
    ph = 2.0 * np.pi * np.cumsum(f) / SR
    sub = np.sin(ph) * (1.0 - np.exp(-t / 0.012)) * np.exp(-t * 1.35)
    # Filtered noise air impact
    rng = np.random.default_rng(101)
    air = rng.normal(0.0, 1.0, (L, 2)).astype(np.float32)
    air = lp(hp(air, 300.0), 3800.0) * np.exp(-t * 3.2)[:, None] * (1.0 - np.exp(-t / 0.02))[:, None]
    # Shimmer chord harmonics (D5, A5, E6, F#6)
    shim = np.zeros((L, 2), dtype=np.float32)
    for k, m in enumerate([74, 81, 88, 93]):
        h = midi_hz(m)
        w = np.sin(2 * np.pi * h * t + k) * (1.0 - np.exp(-t / 0.18)) * np.exp(-t * 1.1)
        pan = -0.6 + 0.4 * k
        shim[:, 0] += w * (0.5 - 0.35 * pan)
        shim[:, 1] += w * (0.5 + 0.35 * pan)
    out = np.column_stack([sub, sub]) * 0.78 + air * 0.20 + shim * 0.09
    return out.astype(np.float32)


def synth_chime(hz: float, dur: float = 1.6) -> np.ndarray:
    L = int(round(dur * SR))
    t = np.arange(L, dtype=np.float32) / SR
    att = 1.0 - np.exp(-t / 0.008)
    s = (0.7 * np.sin(2 * np.pi * hz * t) * np.exp(-t * 2.8)
         + 0.25 * np.sin(2 * np.pi * 2.0 * hz * t) * np.exp(-t * 5.2)
         + 0.10 * np.sin(2 * np.pi * 3.0 * hz * t) * np.exp(-t * 9.0))
    return (s * att).astype(np.float32)


def synth_heartbeat(t_dur: float = 0.32) -> np.ndarray:
    L = int(round(t_dur * SR))
    t = np.arange(L, dtype=np.float32) / SR
    f = 42.0 + 26.0 * np.exp(-t * 22.0)
    ph = 2.0 * np.pi * np.cumsum(f) / SR
    return (np.sin(ph) * (1.0 - np.exp(-t / 0.008)) * np.exp(-t * 11.0)).astype(np.float32)


def build_narration() -> tuple[np.ndarray, np.ndarray]:
    """Place all narration clips and return (stereo_voice, speech_envelope)."""
    voice = np.zeros((N, 2), dtype=np.float32)
    mask = np.zeros(N, dtype=np.float32)
    for c in CUES:
        sr, x = wavfile.read(NAR_DIR / f"{c.id}.wav")
        assert sr == SR
        x = x.astype(np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        # Gentle high-pass + soft vocal leveling
        x = hp(x, 85.0, order=2).astype(np.float32)
        rms = float(np.sqrt(np.mean(x ** 2)) + 1e-6)
        x = x * (0.16 / rms)
        x = np.tanh(x * 1.15) / 1.15
        # Short 8ms fade in/out to avoid clicks
        f = min(len(x) // 4, int(0.008 * SR))
        if f > 0:
            x[:f] *= np.linspace(0, 1, f, dtype=np.float32)
            x[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
        add_stereo(voice, c.start, x, pan=0.0, gain=1.0)
        i0 = int(round(c.start * SR))
        i1 = min(N, i0 + len(x))
        if i1 > i0:
            mask[i0:i1] = 1.0
    # Smooth sidechain envelope (~180 ms lookahead/release)
    win = int(0.32 * SR)
    kernel = np.hanning(win).astype(np.float32)
    kernel /= kernel.sum()
    env = fftconvolve(mask, kernel, mode="same").astype(np.float32)
    env = np.clip(env * 1.4, 0.0, 1.0)
    return voice, env


def build_music() -> tuple[np.ndarray, np.ndarray]:
    """Return (dry_music, wet_send) stereo buffers."""
    dry = np.zeros((N, 2), dtype=np.float32)
    wet = np.zeros((N, 2), dtype=np.float32)
    M = MARKS

    # Chord palette (D minor / Dorian / final D major resolution)
    Dm9    = [38, 50, 57, 60, 64, 69]  # D2 D3 A3 C4 E4 A4
    BbMaj7 = [34, 46, 53, 57, 62, 65]  # Bb1 Bb2 F3 A3 D4 F4
    C69    = [36, 48, 55, 57, 62, 67]  # C2 C3 G3 A3 D4 G4
    Gm9    = [43, 50, 58, 62, 65, 69]  # G2 D3 Bb3 D4 F4 A4
    Asus4  = [33, 45, 52, 57, 62, 64]  # A1 A2 E3 A3 D4 E4
    Fmaj9  = [41, 48, 57, 60, 64, 67]  # F2 C3 A3 C4 E4 G4
    Dmaj9  = [38, 50, 57, 61, 64, 66]  # D2 D3 A3 C#4 E4 F#4 (luminous resolution!)

    # Schedule warm pad progression across all 5 acts
    chords = [
        # Act 0: Pendulum Hook & Title
        (0.0,   12.0, Dm9,    0.20, 900.0),
        (11.5,  14.8, BbMaj7, 0.24, 1050.0),
        (26.3,  7.0,  Gm9,    0.34, 1600.0),
        (33.0,  6.2,  Dm9,    0.36, 1750.0),

        # Act 1: Lorenz (38.4 - 86.9)
        (38.6,  11.5, Dm9,    0.24, 1150.0),
        (49.5,  11.5, C69,    0.25, 1250.0),
        (60.5,  12.5, BbMaj7, 0.30, 1550.0),
        (72.5,  8.0,  Gm9,    0.31, 1650.0),
        (80.0,  7.2,  Asus4,  0.26, 1300.0),

        # Act 2: Logistic (86.9 - 163.1) - gentle during sonification, fuller during bifurcation
        (87.0,  14.0, Dm9,    0.18, 950.0),
        (100.5, 27.5, [38, 50, 57], 0.11, 700.0),  # quiet low drone under marimba notes
        (127.5, 11.5, Dm9,    0.26, 1350.0),
        (138.5, 11.5, BbMaj7, 0.28, 1450.0),
        (149.5, 13.8, Fmaj9,  0.28, 1550.0),

        # Act 3: Mandelbrot Alignment + Deep Dive (163.1 - 214.5)
        (163.0, 13.0, C69,    0.26, 1400.0),
        (175.5, 14.5, Gm9,    0.30, 1550.0),
        (189.8, 9.5,  Dm9,    0.34, 1700.0),
        (198.5, 9.5,  BbMaj7, 0.38, 1950.0),
        (207.4, 7.6,  Dmaj9,  0.42, 2200.0),  # 19.5B-x arrival glow!

        # Act 4: Outro (214.5 - 243.1)
        (214.6, 8.0,  C69,    0.32, 1600.0),
        (222.0, 8.5,  BbMaj7, 0.30, 1450.0),
        (230.0, 12.2, Dm9,    0.32, 1350.0),
    ]
    for t0, dur, notes, g, br in chords:
        pad = synth_pad_chord(notes, dur, attack=1.6, release=2.2, bright=br)
        add_stereo(dry, t0, pad, gain=g * 0.65)
        add_stereo(wet, t0, pad, gain=g * 0.55)

    # Felt piano / bell arpeggio motifs in emotional sections (outside logistic marimba section)
    arp_patterns = [
        # (start, end, step, midi_cycle, gain)
        (33.2,  38.0, 0.50, [62, 69, 72, 76, 81, 76, 72, 69], 0.14),  # Title sparkle
        (62.2,  85.5, 0.48, [62, 65, 69, 74, 76, 74, 69, 65], 0.12),  # Lorenz butterfly
        (134.0, 162.0, 0.45, [62, 69, 74, 77, 81, 77, 74, 69], 0.10), # Bifurcation cosmos
        (190.8, 207.2, 0.34, [62, 69, 74, 76, 81, 86, 81, 76], 0.14), # Mandelbrot deep dive
        (207.8, 214.0, 0.55, [62, 66, 69, 73, 76, 81, 76, 73], 0.16), # Dmaj9 arrival
        (227.5, 240.5, 0.62, [62, 69, 74, 76, 81, 76, 74, 69], 0.14), # Butterfly outro
    ]
    for ts, te, dt, pat, gain in arp_patterns:
        t = ts
        i = 0
        while t < te:
            fade = ramp(t, ts, ts + 1.2) * (1.0 - ramp(t, te - 1.5, te))
            hz = midi_hz(pat[i % len(pat)])
            vel = (0.78 + 0.22 * math.sin(i * 1.1)) * fade * gain
            n_sig = synth_felt_note(hz, dur=2.1, vel=vel)
            pan = 0.42 * math.sin(i * 0.85)
            add_stereo(dry, t, n_sig, pan=pan, gain=0.65)
            add_stereo(wet, t, n_sig, pan=-pan * 0.5, gain=0.75)
            t += dt
            i += 1

    # Deep dive continuous propulsion pulse (190.5 -> 208.0)
    t_d0, t_d1 = DIVE_T0 - 0.5, DIVE_T1 + 0.4
    Ld = int(round((t_d1 - t_d0) * SR))
    td = np.arange(Ld, dtype=np.float32) / SR
    u = td / max(1e-4, t_d1 - t_d0)
    env_d = np.sin(np.pi * np.clip(u, 0, 1)) ** 0.7
    # Gentle ascending harmonic shimmer (Shepard-like illusion using 3 octaves)
    sh = np.zeros((Ld, 2), dtype=np.float32)
    for k in range(3):
        oct_pos = (u * 1.8 + k / 3.0) % 1.0
        bell = np.sin(np.pi * oct_pos) ** 2
        f = 73.416 * (2.0 ** (oct_pos * 2.5))  # D2 sweeping upward smoothly
        ph = 2.0 * np.pi * np.cumsum(f) / SR
        w = np.sin(ph) * bell
        sh[:, 0] += w * (0.55 + 0.35 * math.sin(k * 2.1))
        sh[:, 1] += w * (0.55 - 0.35 * math.sin(k * 2.1))
    # Subtle 120 BPM low pulse under the dive
    pulse = (0.5 + 0.5 * np.cos(2.0 * np.pi * 2.0 * td)) ** 3
    sub_d = np.sin(2.0 * np.pi * 73.416 * td) * (0.35 + 0.65 * pulse) * env_d
    dive_sig = sh * env_d[:, None] * 0.08 + np.column_stack([sub_d, sub_d]) * 0.12
    add_stereo(dry, t_d0, dive_sig, gain=0.8)
    add_stereo(wet, t_d0, sh * env_d[:, None] * 0.11, gain=1.0)

    return dry, wet


def build_sfx() -> tuple[np.ndarray, np.ndarray]:
    """Return (dry_sfx, wet_sfx) stereo buffers."""
    dry = np.zeros((N, 2), dtype=np.float32)
    wet = np.zeros((N, 2), dtype=np.float32)
    M = MARKS

    # 1) Pendulum slow-motion heartbeat leading into burst
    bt = M["burst"]
    hb_t = bt - 5.4
    step = 0.92
    while hb_t < bt - 0.15:
        prog = clamp((hb_t - (bt - 5.4)) / 5.4)
        hb = synth_heartbeat() * (0.14 + 0.24 * prog)
        add_stereo(dry, hb_t, hb, pan=0.0, gain=1.0)
        hb_t += step
        step = max(0.36, step * 0.88)

    # 2) Pendulum burst cinematic boom + shimmer
    boom = synth_sub_boom(3.8)
    add_stereo(dry, bt + 0.08, boom, gain=0.62)
    add_stereo(wet, bt + 0.08, boom * 0.45, gain=1.0)

    # 3) Reveal count & Title chimes
    add_stereo(wet, M["reveal_count"], synth_chime(midi_hz(81), 1.4), pan=0.25, gain=0.14)
    add_stereo(dry, M["reveal_count"], synth_chime(midi_hz(81), 1.4), pan=0.25, gain=0.08)
    add_stereo(wet, M["title"] + 0.1, synth_chime(midi_hz(62), 2.4), pan=-0.2, gain=0.18)
    add_stereo(wet, M["title"] + 0.16, synth_chime(midi_hz(74), 2.4), pan=0.2, gain=0.16)

    # 4) Lorenz key moments
    add_stereo(wet, M["two_runs"], synth_chime(midi_hz(76), 1.5), pan=0.3, gain=0.12)
    add_stereo(wet, M["cloud"] + 0.2, synth_sub_boom(2.6), gain=0.30)

    # 5) Logistic map real-time iterated sonification (256 notes!)
    for (tn, x, r) in NOTES:
        idx = note_index(x)
        hz = note_freq(idx)
        # Prominent during the dedicated listening experiment, softer during sweep/zooms
        if tn < M["sweep"]:
            g = 0.30
        elif tn < M["window"]:
            g = 0.18 * (1.0 - 0.45 * ramp(tn, M["sweep"], M["window"]))
        else:
            g = 0.11 * (1.0 - ramp(tn, M["feigenbaum"] - 1.5, M["feigenbaum"] + 0.5))
        if g <= 0.005:
            continue
        pan = (x - 0.5) * 1.15
        note = synth_marimba_note(hz, dur=0.45, vel=g)
        add_stereo(dry, tn, note, pan=pan, gain=0.82)
        add_stereo(wet, tn, note, pan=pan, gain=0.55)

    # 6) Feigenbaum constant chime
    for i, m in enumerate([74, 76, 81, 86]):
        add_stereo(wet, M["feigenbaum"] + 1.6 + i * 0.35, synth_chime(midi_hz(m), 1.6), pan=-0.3 + 0.2 * i, gain=0.11)

    # 7) Mandelbrot guides & period-3 alignment chimes
    for i, m in enumerate([69, 74, 76, 81]):
        add_stereo(wet, M["guides"] + i * 0.35, synth_chime(midi_hz(m), 1.5), pan=-0.35 + 0.22 * i, gain=0.11)
    add_stereo(wet, M["guide3"] + 0.05, synth_chime(midi_hz(86), 2.2), pan=-0.4, gain=0.16)
    add_stereo(dry, M["guide3"] + 0.05, synth_chime(midi_hz(86), 2.2), pan=-0.4, gain=0.08)

    # 8) Deep dive arrival bell chord (19.5 billion x)
    for k, m in enumerate([62, 69, 73, 78, 86]):
        ch = synth_chime(midi_hz(m), 3.2)
        add_stereo(wet, M["deep"] + 0.15 + k * 0.06, ch, pan=-0.5 + 0.25 * k, gain=0.15)
        add_stereo(dry, M["deep"] + 0.15 + k * 0.06, ch, pan=-0.5 + 0.25 * k, gain=0.07)

    # 9) Outro pendulum & butterfly transition shimmer
    add_stereo(wet, M["outro_pend"] + 0.1, synth_chime(midi_hz(74), 2.0), pan=0.0, gain=0.12)
    add_stereo(wet, M["outro_fly"] + 0.1, synth_chime(midi_hz(81), 2.4), pan=0.0, gain=0.13)

    return dry, wet


def main():
    print("Building narration track...")
    voice, speech_env = build_narration()
    print("Synthesizing score...")
    m_dry, m_wet = build_music()
    print("Synthesizing physical SFX & logistic sonification...")
    s_dry, s_wet = build_sfx()

    print("Convolving stereo hall reverb...")
    ir = make_reverb_ir(2.35)
    wet_in = m_wet + s_wet
    reverb = np.column_stack([
        fftconvolve(wet_in[:, 0], ir[:, 0], mode="full")[:N],
        fftconvolve(wet_in[:, 1], ir[:, 1], mode="full")[:N],
    ]).astype(np.float32)

    # Subtle short room reverb on voice for natural cinema blend
    ir_v = make_reverb_ir(0.65)
    v_rev = np.column_stack([
        fftconvolve(voice[:, 0], ir_v[:, 0], mode="full")[:N],
        fftconvolve(voice[:, 1], ir_v[:, 1], mode="full")[:N],
    ]).astype(np.float32) * 0.065

    # Sidechain ducking: music dips smoothly to 0.44x during speech, rises to 1.0x in pauses
    duck = (1.0 - 0.56 * speech_env)[:, None]
    sfx_duck = (1.0 - 0.25 * speech_env)[:, None]

    mix = (voice * 1.12 + v_rev
           + (m_dry + reverb * 0.52) * duck
           + s_dry * sfx_duck)

    # Clean fade-in / fade-out
    f_in = int(0.8 * SR)
    mix[:f_in] *= np.linspace(0.0, 1.0, f_in, dtype=np.float32)[:, None]
    end_i = min(N, int(round(DURATION * SR)))
    f_out = int(2.0 * SR)
    mix[end_i - f_out:end_i] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32)[:, None]
    mix[end_i:] = 0.0

    # Gentle bus soft-limiter & peak normalize to -1.0 dBFS
    mix = np.tanh(mix * 1.22) / 1.22
    peak = float(np.max(np.abs(mix)) + 1e-8)
    target = 10.0 ** (-1.0 / 20.0)
    mix = (mix * (target / peak)).astype(np.float32)

    rms = float(np.sqrt(np.mean(mix[:end_i] ** 2)))
    print(f"Soundtrack ready: {end_i / SR:.2f}s, peak={np.max(np.abs(mix)):.3f}, rms={20*math.log10(rms):.1f} dBFS")
    wavfile.write(OUT_WAV, SR, (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16))
    print("Wrote", OUT_WAV)


if __name__ == "__main__":
    main()
