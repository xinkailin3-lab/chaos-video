"""Generate a high-CTR 16:9 Bilibili cover image for '差之毫厘：混沌的形状'.

Composites a clean, ultra-crisp hero render of the Lorenz butterfly + subtle
Mandelbrot alignment accent with bold, mobile-readable serif typography.
"""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from gfx import GFX, H, W, F_SERIF, F_SANS, F_MONO
from scenes import Director, TXT_WHITE, TXT_GOLD, TXT_CYAN, TXT_SOFT
from timeline import MARKS

ROOT = Path(__file__).parent
OUT = ROOT / "B站封面_差之毫厘_混沌的形状_16x9.png"


def make_cover():
    g = GFX()
    d = Director(g)

    # Render a clean textless hero frame of the Lorenz butterfly (slightly offset right)
    # and blend a subtle hint of the deep-dive Mandelbrot spiral in the upper-left corner
    M = MARKS
    t_fly = M["cloud"] + 12.2
    g.begin_scene(bg=((0.006, 0.009, 0.020), (0.020, 0.028, 0.060)), bg_amt=1.0, t=t_fly)
    # Draw full-wings butterfly shifted gracefully
    d.lorenz.draw_butterfly(g, 11.8, alpha=1.18, dist=62.0, sweep=0.35, az0=-0.78, ribbon_frac=1.0, show_cloud=True)
    g.post(exposure=1.12, bloom=0.72, vignette=0.58, grain=0.02, fade=1.0)
    raw = g.finish()
    bg_img = Image.fromarray(np.frombuffer(raw, np.uint8).reshape(H, W, 3)[::-1]).convert("RGBA")

    # Add a soft cinematic dark gradient on the left/bottom for effortless mobile thumbnail readability
    grad = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    px = np.zeros((H, W, 4), np.uint8)
    xx = np.linspace(0, 1, W, dtype=np.float32)[None, :]
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    # Left vignette + bottom scrim
    a = np.clip((1.0 - xx / 0.65) * 0.62, 0.0, 0.62) + np.clip((yy - 0.58) / 0.42 * 0.45, 0.0, 0.45)
    px[..., 0] = 6
    px[..., 1] = 10
    px[..., 2] = 22
    px[..., 3] = (np.clip(a, 0.0, 0.78) * 255).astype(np.uint8)
    bg_img = Image.alpha_composite(bg_img, Image.fromarray(px, "RGBA"))

    # Typography layer
    txt_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(txt_layer)

    def font(path, sz, weight=None):
        f = ImageFont.truetype(path, sz)
        if weight is not None:
            try:
                f.set_variation_by_axes([weight])
            except Exception:
                pass
        return f

    def draw_glow_text(xy, text, f, fill, glow_col=(0, 0, 0), glow_r=14, spacing=0):
        # Shadow / glow pass
        tmp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        td = ImageDraw.Draw(tmp)
        x, y = xy
        for ch in text:
            td.text((x, y), ch, font=f, fill=(*glow_col, 230))
            x += f.getlength(ch) + spacing
        sh = tmp.filter(ImageFilter.GaussianBlur(glow_r))
        txt_layer.alpha_composite(sh)
        x, y = xy
        for ch in text:
            draw.text((x, y), ch, font=f, fill=(*fill, 255))
            x += f.getlength(ch) + spacing

    # Top-left tag pill
    f_tag = font(F_SANS, 34, weight=600)
    tag_rect = [96, 86, 560, 152]
    draw.rounded_rectangle(tag_rect, radius=33, fill=(14, 24, 48, 195), outline=(255, 206, 112, 220), width=3)
    draw.text((132, 97), "100% 纯代码 GPU 渲染", font=f_tag, fill=(255, 218, 136, 255))

    # Hero title (huge & crisp for Bilibili mobile feed)
    f_h1 = font(F_SERIF, 178, weight=800)
    draw_glow_text((92, 230), "差之毫厘", f_h1, (252, 254, 255), glow_col=(4, 10, 24), glow_r=22, spacing=14)

    # Gold accent bar
    draw.rectangle([100, 462, 650, 470], fill=(255, 204, 102, 245))

    # Subtitle
    f_h2 = font(F_SANS, 96, weight=700)
    draw_glow_text((96, 505), "混沌的形状", f_h2, (255, 214, 122), glow_col=(8, 12, 28), glow_r=18, spacing=12)

    # Hook line (the curiosity trigger!)
    f_sub = font(F_SANS, 44, weight=500)
    draw_glow_text((100, 668), "一万个双摆 · 洛伦兹蝴蝶 · 百亿倍曼德博深潜",
                   f_sub, (156, 232, 255), glow_col=(4, 10, 24), glow_r=12, spacing=2)

    # Bottom technical badge
    f_en = font(F_MONO, 26)
    draw_glow_text((102, 956), "THE SHAPE OF CHAOS   |   1080P 60FPS   ·   PYTHON + MODERNGL HDR",
                   f_en, (198, 214, 236), glow_col=(0, 0, 0), glow_r=8, spacing=1)

    out = Image.alpha_composite(bg_img, txt_layer).convert("RGB")
    out.save(OUT, quality=96)
    print("Cover saved:", OUT)


if __name__ == "__main__":
    make_cover()
