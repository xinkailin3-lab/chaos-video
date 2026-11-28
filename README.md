# 差之毫厘：混沌的形状（The Shape of Chaos）

![差之毫厘：混沌的形状 封面](./B站封面_差之毫厘_混沌的形状_16x9.png)

一个 **100% 纯代码生成** 的 4 分钟 1080p 60fps 混沌理论科普视频：融合 RK4 一万双摆数值模拟、洛伦兹奇异吸引子三维点云、逻辑斯蒂映射实时音频化与费根鲍姆常数、以及采用扰动算法（Perturbation Theory）的百亿倍曼德博集合 GPU 深潜，并配备全自动 Edge-TTS 旁白、原创 D 小调新古典配乐与物理声效。

> 📥 **高清成片下载（1080p 60fps · 982.9 MB）**：由于成品 `.mp4` 超过 GitHub 单文件 100 MB 限制，已托管于 [**GitHub Releases**](https://github.com/xinkailin3-lab/chaos-video/releases/latest)（建议佩戴耳机观看）。

---

## 精选画面预览

| 1. 一万个双摆同步破碎爆发 | 2. 洛伦兹奇异吸引子（蝴蝶效应） | 3. 逻辑斯蒂映射分岔图 |
| :---: | :---: | :---: |
| ![一万个双摆爆发](./assets/01_pendulum_burst.jpg) | ![洛伦兹蝴蝶](./assets/02_lorenz_butterfly.jpg) | ![逻辑斯蒂分岔图](./assets/03_logistic_bifurcation.jpg) |
| **4. 费根鲍姆普适常数 ($\delta \approx 4.669$)** | **5. 分岔图与曼德博集合对齐映射** | **6. 百亿倍曼德博深潜** |
| ![费根鲍姆常数](./assets/04_feigenbaum_constant.jpg) | ![分岔图与曼德博对齐](./assets/05_mandelbrot_align.jpg) | ![百亿倍曼德博深潜](./assets/06_mandelbrot_deep_dive.jpg) |

---

## 视频章节与数学内容

全片时长 **4 分 03 秒**（243.14 秒 / 14,588 帧，1920×1080 @ 60 fps），所有镜头、旁白字幕、配乐和音效均通过 [`script.py`](./script.py) → [`timeline.py`](./timeline.py) → [`events.py`](./events.py) 精确同步：

| 章节 | 起始时间 | 主题与核心现象 | 数值 / 渲染技术 |
| :--- | :--- | :--- | :--- |
| **01 · 双摆爆发** | `0:00` | 一万个起始角仅差 $10^{-9}\text{ rad}$（1 米杆上的 1 纳米）的双摆从完全步调一致瞬间撕裂 | 4 阶龙格-库塔法（RK4）16 倍子步长预计算 10,000 条轨迹 |
| **02 · 洛伦兹吸引子** | `0:38` | 重现 1961 年 `0.506127` vs `0.506` 天气模拟分岔，展开三维「奇异吸引子」双翼 | 洛伦兹方程组实时积分、三维发光丝带与点云相机轨道 |
| **03 · 逻辑斯蒂映射** | `1:27` | 从 $x_{n+1} = r x_n (1 - x_n)$ 聆听倍周期分岔、周期三秩序窗口、自相似与费根鲍姆常数 $\delta \approx 4.669\dots$ | 将 256 次真实迭代值直接映射为乐音，同步绘制高密分岔点云 |
| **04 · 曼德博深潜** | `2:43` | 展示分岔图与复平面 $z_{n+1} = z_n^2 + c$ 的一一对应，潜入百亿倍深处再见迷你曼德博集合 | 任意精度参考轨道 + GPU 扰动（Perturbation）着色器 |
| **05 · 尾声** | `3:35` | 回归双摆与蝴蝶，呼应「最简单的规则，也能长出无穷的复杂」 | 终幕收束与片尾字幕卡 |

---

## 项目结构

```text
chaos-video/
├── script.py                        # 全片 41 条中文旁白文案、节奏停顿与视觉标记（Marks）
├── tts.py                           # Edge-TTS 语音合成、48 kHz 静音裁剪与实测时长导出
├── timeline.py                      # 基于实测语音时长自动推算全局绝对时间轴
├── sims.py                          # 双摆、洛伦兹系统、逻辑斯蒂分岔与曼德博核点数学求解
├── precompute.py                    # 10,000 双摆轨迹预计算与发散时刻标定
├── events.py                        # 渲染器与音频引擎共享的编排曲线、音符事件与深潜路径
├── audio.py                         # 48 kHz 立体声混音（旁白 + 原创配乐侧链闪避 + 物理声效）
├── gfx.py                           # ModernGL 4.3 Core HDR 管线、Bloom、粗线几何着色器与深潜着色器
├── scenes.py                        # 五大章节导演类与 3D/2D 场景视觉实现
├── render.py                        # 18 张关键帧质检渲染 & 1080p 60fps 全片 FFmpeg 管道编码
├── make_cover.py                    # B 站 16:9 高清海报封面生成器
├── B站封面_差之毫厘_混沌的形状_16x9.png  # 成品 16:9 B 站封面（1920×1080）
├── assets/                          # README 展示用精选 1080p 预览图
└── requirements.txt                 # Python 依赖清单
```

---

## 本地复现指南

### 环境要求
- Python 3.10+ 与支持 **OpenGL 4.3+** 的独立显卡（`gfx.py` 使用 Geometry Shader 与 Compute/Perturbation 着色器）
- 联网环境（仅第一步 `tts.py` 调用 Microsoft Edge-TTS 合成中文旁白 `zh-CN-YunxiNeural` 时需要）
- 字体依赖（`gfx.py` 默认读取 `C:/Windows/Fonts/`，非 Windows 环境请修改 `gfx.py` 顶部字体常量）：
  - `NotoSansSC-VF.ttf`、`NotoSerifSC-VF.ttf`
  - `georgia.ttf`、`georgiai.ttf`、`cambria.ttc`、`CascadiaMono.ttf`

### 完整渲染流程

```bash
# 1. 创建虚拟环境并安装依赖
python -m venv .venv
# Windows PowerShell 激活：
.\.venv\Scripts\Activate.ps1
# Linux / macOS 激活：
# source .venv/bin/activate
pip install -r requirements.txt

# 2. 合成 41 条旁白音频并测量精确时长（生成 narration/ 与 durations.json）
python tts.py

# 3. 预计算 10,000 个双摆 26 秒轨迹（生成 cache/pendulums.npy，约 119 MB）
python precompute.py

# 4. 合成全片 48 kHz 立体声总音轨（旁白 + 配乐 + 物理音效 -> soundtrack.wav）
python audio.py

# 5. （可选）快速渲染 18 张关键帧预览图至 previews/
python render.py --preview

# 6. 渲染完整 1080p 60fps 成片（输出 差之毫厘_混沌的形状_1080p60.mp4）
python render.py

# 7. （可选）重新生成 16:9 B 站封面
python make_cover.py
```

---

## 成片技术参数

- **分辨率 / 帧率**：1920 × 1080 · 60 fps
- **时长**：04:03（243.13 s / 14,588 帧）
- **视频编码**：H.264 (`libx264`, `-crf 16`, `yuv420p`, BT.709, `+faststart`)
- **音频编码**：AAC-LC 320 kbps · 48 kHz 立体声
