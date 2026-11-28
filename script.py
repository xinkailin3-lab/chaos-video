"""Narration script and event sequence for "差之毫厘：混沌的形状".

The sequence is a flat list of Cue (spoken line) and Pause / Mark items.
timeline.py walks this list, using the measured TTS durations, to compute
absolute times for every cue and every visual event marker.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Cue:
    id: str
    sub: str          # on-screen subtitle
    say: str = ""     # text sent to TTS (defaults to sub)
    pre: float = 0.35  # silence before this line


@dataclass(frozen=True)
class Pause:
    seconds: float


@dataclass(frozen=True)
class Mark:
    tag: str


SEQ = [
    # ------------------------------------------------------------ HOOK
    Mark("scene:pendulum"),
    Pause(2.6),
    Cue("p1", "这里有一个双摆。两根杆，一个铰链，简单得不能再简单。"),
    Pause(0.6),
    Cue("p2", "但其实，你看到的不是一个——"),
    Mark("reveal_count"),
    Cue("p3", "而是一万个。", pre=0.25),
    Pause(0.5),
    Cue("p4", "它们的起始角度，彼此只差十亿分之一弧度。",
        "它们的起始角度，彼此只差十亿分之一弧度。"),
    Cue("p4b", "放在一米长的杆上，相当于一纳米。"),
    Pause(0.4),
    Cue("p5", "一开始，它们步调完全一致。"),
    Pause(1.6),
    Cue("p6", "直到某一刻——"),
    Mark("burst"),
    Pause(3.6),
    Cue("p7", "规律，碎了。"),
    Pause(1.4),
    Mark("title"),
    Pause(5.2),

    # ------------------------------------------------------------ LORENZ
    Mark("scene:lorenz"),
    Pause(0.8),
    Cue("l1", "1961 年，气象学家爱德华·洛伦兹，在电脑上模拟天气。",
        "一九六一年，气象学家爱德华·洛伦兹，在电脑上模拟天气。"),
    Mark("two_runs"),
    Cue("l2", "有一次为了省事，他把一个数从 0.506127 四舍五入成了 0.506。",
        "有一次为了省事，他把一个数，从零点五零六一二七，四舍五入成了零点五零六。"),
    Cue("l3", "差别不到万分之二。可几周之后的天气，变得面目全非。"),
    Pause(0.6),
    Mark("equations"),
    Cue("l4", "他把大气的对流，简化成了三个方程。"),
    Pause(0.6),
    Mark("cloud"),
    Cue("l5", "把一团点丢进去，它们画出了一只……蝴蝶。",
        "把一团点丢进去，它们画出了一只，蝴蝶。"),
    Pause(2.6),
    Cue("l6", "每一条轨迹都永不重复、永不相交，却永远逃不出这对翅膀。"),
    Cue("l7", "混沌，不是混乱。它有形状——数学家称之为「奇异吸引子」。",
        "混沌，不是混乱。它有形状。数学家称之为，奇异吸引子。"),
    Cue("l8", "「蝴蝶效应」这个名字，也正是从这里诞生的。",
        "蝴蝶效应这个名字，也正是从这里诞生的。"),
    Pause(1.6),

    # ------------------------------------------------------------ LOGISTIC
    Mark("scene:logistic"),
    Pause(0.6),
    Cue("g1", "如果三个方程还嫌复杂，那就只用一个。"),
    Mark("formula"),
    Cue("g2", "这是逻辑斯蒂映射。x 是兔子的数量，r 是繁殖率——今年的数量，决定明年的数量。",
        "这是逻辑斯蒂映射。x是兔子的数量，r是繁殖率。今年的数量，决定明年的数量。"),
    Pause(0.4),
    Mark("listen"),
    Cue("g2b", "我们把每一年的数量，变成一个音符。听——"),
    Mark("r_stable"),
    Pause(1.2),
    Cue("g3", "当 r 比较小，兔子数量会稳定在一个值。",
        "当r比较小，兔子数量会稳定在一个值。"),
    Pause(1.4),
    Mark("r_two"),
    Cue("g4", "r 超过 3，它开始在两个值之间来回跳。",
        "r超过三，它开始在两个值之间来回跳。"),
    Pause(2.0),
    Mark("r_four"),
    Cue("g5", "继续增大，变成四个、八个、十六个……",
        "继续增大，变成四个，八个，十六个。"),
    Pause(1.4),
    Mark("r_chaos"),
    Cue("g6", "到了 3.57 附近——混沌降临。",
        "到了三点五七附近，混沌降临。"),
    Pause(2.2),
    Mark("sweep"),
    Cue("g7", "把每一个 r 的结局画在一起，就得到了这张分岔图。",
        "把每一个r的结局画在一起，就得到了这张分岔图。"),
    Pause(2.4),
    Mark("window"),
    Cue("g8", "注意看，在混沌深处，还藏着突然恢复秩序的「窗口」。",
        "注意看，在混沌深处，还藏着突然恢复秩序的窗口。"),
    Pause(0.8),
    Mark("selfsim"),
    Cue("g9", "而放大其中任何一处分叉，你会看到和整体一模一样的结构。"),
    Pause(1.6),
    Mark("feigenbaum"),
    Cue("g10", "更神奇的是，相邻两次分叉的间距之比，会趋近于一个常数：4.669……",
        "更神奇的是，相邻两次分叉的间距之比，会趋近于一个常数：四点六六九。"),
    Cue("g11", "费根鲍姆发现，任何以这种方式走向混沌的系统，都会遇到这个数。"),
    Cue("g12", "它就像混沌世界里的 π。", "它就像混沌世界里的派。"),
    Pause(1.5),

    # ------------------------------------------------------------ MANDELBROT
    Mark("scene:mandel"),
    Pause(0.4),
    Mark("warp"),
    Cue("m1", "现在，把这张分岔图换一个坐标系。"),
    Pause(1.2),
    Mark("mandel_in"),
    Cue("m2", "把公式换成复数：z 等于 z 的平方加 c。",
        "把公式换成复数：z等于z的平方，加c。"),
    Pause(0.8),
    Mark("guides"),
    Cue("m3", "分岔图上的每一次分叉，都恰好对应着曼德博集合上的一个圆盘。"),
    Mark("guide3"),
    Cue("m4", "就连那扇「周期三」的窗口，也对应着针尖上一个小小的……曼德博集合。",
        "就连那扇周期三的窗口，也对应着针尖上，一个小小的，曼德博集合。"),
    Pause(0.6),
    Cue("m5", "原来，它们从一开始，就是同一个东西。"),
    Pause(1.2),
    Mark("dive"),
    Cue("m6", "让我们，潜下去。"),
    Pause(15.5),
    Mark("deep"),
    Cue("m7", "在一百亿倍的深处，它又一次看见了自己。"),
    Pause(3.2),

    # ------------------------------------------------------------ OUTRO
    Mark("scene:outro"),
    Pause(0.4),
    Cue("o1", "混沌告诉我们两件事。"),
    Cue("o2", "第一，最简单的规则，也能长出无穷的复杂。"),
    Pause(0.6),
    Mark("outro_pend"),
    Cue("o3", "第二，再微小的差别，终将改变一切。"),
    Pause(1.4),
    Mark("outro_fly"),
    Cue("o4", "所以，如果你看到了这里——"),
    Cue("o5", "你随手点下的一个赞，也许就是另一只蝴蝶，扇动的翅膀。"),
    Pause(1.2),
    Mark("endcard"),
    Pause(7.5),
    Mark("end"),
]

VOICE = "zh-CN-YunxiNeural"
RATE = "-6%"
