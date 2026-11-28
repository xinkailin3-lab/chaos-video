"""Generate narration clips with edge-tts, decode to 48 kHz mono WAV,
trim leading/trailing silence and record durations."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import edge_tts
import imageio_ffmpeg
import numpy as np
from scipy.io import wavfile

from script import SEQ, Cue, VOICE, RATE

SR = 48000
OUT = Path(__file__).parent / "narration"
OUT.mkdir(exist_ok=True)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


async def synth(cue: Cue, force: bool):
    mp3 = OUT / f"{cue.id}.mp3"
    if force or not mp3.exists():
        for attempt in range(4):
            try:
                await edge_tts.Communicate(cue.say or cue.sub, VOICE, rate=RATE).save(str(mp3))
                break
            except Exception as e:  # network hiccups
                print("retry", cue.id, e)
                await asyncio.sleep(2)
    return mp3


def decode_trim(mp3: Path) -> np.ndarray:
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(mp3), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
        capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.float32).copy()
    env = np.convolve(np.abs(x), np.ones(480) / 480, mode="same")
    idx = np.where(env > 0.006)[0]
    if len(idx):
        a = max(0, idx[0] - 960)
        b = min(len(x), idx[-1] + 2400)
        x = x[a:b]
    return x


async def main(force=False):
    cues = [c for c in SEQ if isinstance(c, Cue)]
    durs = {}
    for c in cues:
        mp3 = await synth(c, force)
        x = decode_trim(mp3)
        wavfile.write(OUT / f"{c.id}.wav", SR, x)
        durs[c.id] = len(x) / SR
        print(f"{c.id:5s} {durs[c.id]:5.2f}s  {c.sub}")
    (OUT / "durations.json").write_text(json.dumps(durs, indent=1, ensure_ascii=False), encoding="utf-8")
    print("total speech", sum(durs.values()))


if __name__ == "__main__":
    asyncio.run(main(force="--force" in sys.argv))
