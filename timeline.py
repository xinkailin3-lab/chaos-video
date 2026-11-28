"""Absolute timeline built from script.SEQ and measured narration durations."""

import json
from dataclasses import dataclass
from pathlib import Path

from script import SEQ, Cue, Pause, Mark

FPS = 60
W, H = 1920, 1080
SR = 48000
ROOT = Path(__file__).parent


@dataclass
class TCue:
    id: str
    sub: str
    start: float
    end: float


def build():
    durs = json.loads((ROOT / "narration" / "durations.json").read_text(encoding="utf-8"))
    t = 0.0
    cues, marks = [], {}
    for item in SEQ:
        if isinstance(item, Pause):
            t += item.seconds
        elif isinstance(item, Mark):
            marks[item.tag] = t
        elif isinstance(item, Cue):
            t += item.pre
            d = durs[item.id]
            cues.append(TCue(item.id, item.sub, t, t + d))
            t += d
    return cues, marks


CUES, MARKS = build()
CUE = {c.id: c for c in CUES}
DURATION = MARKS["end"]
TOTAL_FRAMES = int(round(DURATION * FPS))

SCENES = ["pendulum", "lorenz", "logistic", "mandel", "outro"]


def scene_range(name):
    s = MARKS["scene:" + name]
    i = SCENES.index(name)
    e = MARKS["scene:" + SCENES[i + 1]] if i + 1 < len(SCENES) else DURATION
    return s, e


if __name__ == "__main__":
    for k, v in MARKS.items():
        print(f"{v:7.2f}  {k}")
    print("duration", DURATION, "frames", TOTAL_FRAMES)
