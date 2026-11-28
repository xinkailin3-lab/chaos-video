"""OpenGL infrastructure: HDR targets, bloom, thick-line / point / sprite
programs, text rendering and the perturbation Mandelbrot shader."""

import os

os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")  # prefer the discrete NVIDIA GPU

import math
from functools import lru_cache

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1920, 1080
FONT_DIR = "C:/Windows/Fonts/"
F_SANS = FONT_DIR + "NotoSansSC-VF.ttf"
F_SERIF = FONT_DIR + "NotoSerifSC-VF.ttf"
F_LATIN = FONT_DIR + "georgia.ttf"
F_LATIN_I = FONT_DIR + "georgiai.ttf"
F_MATH = FONT_DIR + "cambria.ttc"
F_MONO = FONT_DIR + "CascadiaMono.ttf"

# ---------------------------------------------------------------------------- shaders
LINE_VS = """
#version 430
in vec3 in_pos; in vec4 in_col;
uniform mat4 u_mvp;
out vec4 g_col;
void main(){ gl_Position = u_mvp * vec4(in_pos, 1.0); g_col = in_col; }
"""
LINE_GS = """
#version 430
layout(lines) in; layout(triangle_strip, max_vertices = 4) out;
in vec4 g_col[]; out vec4 f_col; out float f_off;
uniform vec2 u_res; uniform float u_width; uniform float u_feather;
void main(){
  vec4 a = gl_in[0].gl_Position, b = gl_in[1].gl_Position;
  if (a.w <= 0.01 || b.w <= 0.01) return;
  vec2 pa = a.xy / a.w * 0.5 * u_res, pb = b.xy / b.w * 0.5 * u_res;
  vec2 d = pb - pa; float len = length(d);
  d = len > 1e-4 ? d / len : vec2(1.0, 0.0);
  vec2 n = vec2(-d.y, d.x);
  float hw = 0.5 * u_width + u_feather;
  vec2 ext = d * u_feather * 0.5;
  vec2 o[4] = vec2[](pa - ext + n * hw, pa - ext - n * hw, pb + ext + n * hw, pb + ext - n * hw);
  float s[4] = float[](1.0, -1.0, 1.0, -1.0);
  vec4 c[4] = vec4[](g_col[0], g_col[0], g_col[1], g_col[1]);
  for (int i = 0; i < 4; i++){
    gl_Position = vec4(o[i] / (0.5 * u_res), 0.0, 1.0);
    f_col = c[i]; f_off = s[i]; EmitVertex();
  }
  EndPrimitive();
}
"""
LINE_FS = """
#version 430
in vec4 f_col; in float f_off; out vec4 frag;
uniform float u_width; uniform float u_feather; uniform float u_gain;
void main(){
  float hw = 0.5 * u_width + u_feather;
  float dpx = abs(f_off) * hw;
  float a = 1.0 - smoothstep(0.5 * u_width - 0.5, hw, dpx);
  a *= f_col.a;
  frag = vec4(f_col.rgb * a * u_gain, a);
}
"""
POINT_VS = """
#version 430
in vec3 in_pos; in vec4 in_col; in float in_size;
uniform mat4 u_mvp; uniform float u_size;
out vec4 f_col;
void main(){ gl_Position = u_mvp * vec4(in_pos, 1.0); gl_PointSize = u_size * in_size; f_col = in_col; }
"""
POINT_FS = """
#version 430
in vec4 f_col; out vec4 frag; uniform float u_gain; uniform float u_hard;
void main(){
  vec2 p = gl_PointCoord * 2.0 - 1.0; float r2 = dot(p, p);
  if (r2 > 1.0) discard;
  float a = mix(exp(-r2 * 4.0), 1.0 - smoothstep(0.6, 1.0, sqrt(r2)), u_hard) * f_col.a;
  frag = vec4(f_col.rgb * a * u_gain, a);
}
"""
QUAD_VS = """
#version 430
in vec2 in_pos; out vec2 uv;
void main(){ uv = in_pos * 0.5 + 0.5; gl_Position = vec4(in_pos, 0.0, 1.0); }
"""
SPRITE_VS = """
#version 430
in vec2 in_pos; out vec2 uv;
uniform vec4 u_rect; uniform vec2 u_res; uniform float u_rot;
void main(){
  uv = in_pos;
  vec2 c = u_rect.xy + 0.5 * u_rect.zw;
  vec2 p = (in_pos - 0.5) * u_rect.zw;
  float cs = cos(u_rot), sn = sin(u_rot);
  p = vec2(cs * p.x - sn * p.y, sn * p.x + cs * p.y) + c;
  gl_Position = vec4(p.x / u_res.x * 2.0 - 1.0, 1.0 - p.y / u_res.y * 2.0, 0.0, 1.0);
}
"""
SPRITE_FS = """
#version 430
in vec2 uv; out vec4 frag; uniform sampler2D u_tex; uniform float u_alpha; uniform vec3 u_tint;
void main(){ vec4 c = texture(u_tex, uv); frag = vec4(c.rgb * u_tint, c.a) * u_alpha; }
"""
BG_FS = """
#version 430
in vec2 uv; out vec4 frag; uniform vec3 u_c0; uniform vec3 u_c1; uniform float u_time; uniform float u_amt;
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);
  return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y); }
void main(){
  vec2 p = (uv - 0.5) * vec2(1.7778, 1.0);
  float r = length(p);
  float n = 0.0, a = 0.5; vec2 q = p * 2.2 + vec2(u_time * 0.01, 0.0);
  for (int i = 0; i < 5; i++){ n += a * noise(q); q *= 2.03; a *= 0.5; }
  vec3 c = mix(u_c1, u_c0, smoothstep(0.0, 1.1, r));
  c *= 0.75 + 0.5 * n;
  frag = vec4(c * u_amt, 1.0);
}
"""
DOWN_FS = """
#version 430
in vec2 uv; out vec4 frag; uniform sampler2D u_src; uniform vec2 u_texel; uniform float u_thresh;
void main(){
  vec2 o = u_texel;
  vec3 c = texture(u_src, uv).rgb * 4.0;
  c += texture(u_src, uv + vec2(-o.x, -o.y)).rgb + texture(u_src, uv + vec2(o.x, -o.y)).rgb;
  c += texture(u_src, uv + vec2(-o.x, o.y)).rgb + texture(u_src, uv + vec2(o.x, o.y)).rgb;
  c /= 8.0;
  if (u_thresh > 0.0){ float l = max(c.r, max(c.g, c.b)); c *= max(l - u_thresh, 0.0) / max(l, 1e-4); }
  frag = vec4(min(c, vec3(60.0)), 1.0);
}
"""
UP_FS = """
#version 430
in vec2 uv; out vec4 frag; uniform sampler2D u_src; uniform sampler2D u_add; uniform vec2 u_texel;
void main(){
  vec2 o = u_texel;
  vec3 c = vec3(0.0);
  c += texture(u_src, uv + vec2(-2.0*o.x, 0.0)).rgb + texture(u_src, uv + vec2(2.0*o.x, 0.0)).rgb;
  c += texture(u_src, uv + vec2(0.0, -2.0*o.y)).rgb + texture(u_src, uv + vec2(0.0, 2.0*o.y)).rgb;
  c += (texture(u_src, uv + vec2(-o.x, -o.y)).rgb + texture(u_src, uv + vec2(o.x, -o.y)).rgb
      + texture(u_src, uv + vec2(-o.x, o.y)).rgb + texture(u_src, uv + vec2(o.x, o.y)).rgb) * 2.0;
  c /= 12.0;
  frag = vec4(c + texture(u_add, uv).rgb, 1.0);
}
"""
POST_FS = """
#version 430
in vec2 uv; out vec4 frag;
uniform sampler2D u_scene; uniform sampler2D u_bloom;
uniform float u_exposure; uniform float u_bloom_amt; uniform float u_vignette; uniform float u_grain;
uniform float u_seed; uniform float u_fade; uniform float u_chroma; uniform float u_flash;
float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233)) + u_seed) * 43758.5453); }
vec3 aces(vec3 x){ return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14), 0.0, 1.0); }
void main(){
  vec2 d = uv - 0.5;
  vec3 c;
  if (u_chroma > 0.0){
    vec2 o = d * u_chroma * 0.012;
    c = vec3(texture(u_scene, uv + o).r, texture(u_scene, uv).g, texture(u_scene, uv - o).b);
  } else c = texture(u_scene, uv).rgb;
  c += texture(u_bloom, uv).rgb * u_bloom_amt;
  c *= u_exposure;
  c += vec3(u_flash);
  c = aces(c);
  float v = 1.0 - u_vignette * smoothstep(0.35, 0.95, length(d * vec2(1.25, 1.0)));
  c *= v;
  c = pow(c, vec3(1.0 / 2.2));
  c += (hash(uv * 1000.0) - 0.5) * u_grain;
  frag = vec4(c * u_fade, 1.0);
}
"""
DENSITY_VS = """
#version 430
in vec2 in_rx;
uniform vec4 u_view;   // r0 r1 x0 x1
uniform vec4 u_rect;   // px x0 y0 x1 y1 (layout A)
uniform vec4 u_lb;     // layout B: cre_center, scale, axis_y(px of z=0), zscale(px per unit z)
uniform float u_warp; uniform float u_reveal; uniform vec2 u_res;
out float v_x; out float v_keep;
void main(){
  float r = in_rx.x, x = in_rx.y;
  vec2 pa = vec2(mix(u_rect.x, u_rect.z, (r - u_view.x) / (u_view.y - u_view.x)),
                 mix(u_rect.w, u_rect.y, (x - u_view.z) / (u_view.w - u_view.z)));
  float c = r * 0.5 - r * r * 0.25; float z = r * (0.5 - x);
  vec2 pb = vec2(0.5 * u_res.x + (c - u_lb.x) / u_lb.y, u_lb.z - z * u_lb.w);
  vec2 p = mix(pa, pb, u_warp);
  v_keep = (r <= u_reveal) ? 1.0 : 0.0;
  v_x = x;
  gl_Position = vec4(p.x / u_res.x * 2.0 - 1.0, 1.0 - p.y / u_res.y * 2.0, 0.0, 1.0);
  gl_PointSize = 1.0;
}
"""
DENSITY_FS = """
#version 430
in float v_x; in float v_keep; out vec4 frag;
void main(){ if (v_keep < 0.5) discard; frag = vec4(1.0, v_x, 0.0, 0.0); }
"""
COLORIZE_FS = """
#version 430
in vec2 uv; out vec4 frag; uniform sampler2D u_den; uniform float u_k; uniform float u_gain;
vec3 pal(float t){
  vec3 a = vec3(0.22, 0.55, 1.00), b = vec3(0.55, 0.95, 0.95), c = vec3(1.00, 0.80, 0.42), d = vec3(1.0, 0.45, 0.62);
  t = clamp(t, 0.0, 1.0);
  if (t < 0.33) return mix(a, b, t / 0.33);
  if (t < 0.66) return mix(b, c, (t - 0.33) / 0.33);
  return mix(c, d, (t - 0.66) / 0.34);
}
void main(){
  vec4 s = texture(u_den, uv);
  if (s.r <= 0.0){ frag = vec4(0.0); return; }
  float avg = s.g / s.r;
  float I = log(1.0 + s.r * u_k) / log(1.0 + 400.0 * u_k);
  frag = vec4(pal(avg) * I * u_gain, 1.0);
}
"""
DECAY_FS = """
#version 430
in vec2 uv; out vec4 frag; uniform sampler2D u_src; uniform float u_decay;
void main(){ frag = vec4(texture(u_src, uv).rgb * u_decay, 1.0); }
"""
COPY_FS = """
#version 430
in vec2 uv; out vec4 frag; uniform sampler2D u_src; uniform float u_gain;
void main(){ frag = vec4(texture(u_src, uv).rgb * u_gain, 1.0); }
"""
MANDEL_FS = """
#version 430
out vec4 frag;
uniform vec2 u_dc0;     // (view centre - reference) in complex units
uniform float u_scale;  // complex units per pixel
uniform vec2 u_rot;     // cos, sin
uniform vec4 u_vp;      // viewport x, y (GL, bottom-left), w, h in pixels
uniform sampler2D u_ref; uniform int u_period; uniform int u_maxit;
uniform float u_alpha; uniform float u_phase; uniform int u_ss;
uniform float u_mask_y; uniform float u_mask_soft;  // GL y below which fade (split layout)
uniform float u_glow;
vec2 cm(vec2 a, vec2 b){ return vec2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }
vec3 grad(float t){
  t = fract(t);
  vec3 c0 = vec3(0.012, 0.025, 0.095);
  vec3 c1 = vec3(0.050, 0.300, 0.680);
  vec3 c2 = vec3(0.140, 0.680, 0.800);
  vec3 c3 = vec3(0.920, 0.620, 0.160);
  vec3 c4 = vec3(0.680, 0.140, 0.360);
  vec3 c5 = vec3(0.180, 0.080, 0.420);
  float s = t * 6.0;
  if (s < 1.0) return mix(c0, c1, s);
  if (s < 2.0) return mix(c1, c2, s - 1.0);
  if (s < 3.0) return mix(c2, c3, s - 2.0);
  if (s < 4.0) return mix(c3, c4, s - 3.0);
  if (s < 5.0) return mix(c4, c5, s - 4.0);
  return mix(c5, c0, s - 5.0);
}
vec3 sample_px(vec2 px){
  vec2 off = (px - (u_vp.xy + 0.5 * u_vp.zw)) * u_scale;
  vec2 dc = u_dc0 + vec2(u_rot.x * off.x - u_rot.y * off.y, u_rot.y * off.x + u_rot.x * off.y);
  vec2 dl = vec2(0.0), z = vec2(0.0), dz = vec2(0.0);
  float log_dz_scale = 0.0;
  int m = 0; int i; float r2 = 0.0;
  for (i = 0; i < u_maxit; i++){
    vec2 Zm = texelFetch(u_ref, ivec2(m, 0), 0).xy;
    dz = 2.0 * cm(z, dz) + (log_dz_scale == 0.0 ? vec2(1.0, 0.0) : vec2(0.0));
    float dz2 = dot(dz, dz);
    if (dz2 > 1e20){
      dz *= 1e-10;
      log_dz_scale += 23.02585093; // 10 * ln(10)
    }
    dl = 2.0 * cm(Zm, dl) + cm(dl, dl) + dc;
    m++;
    z = texelFetch(u_ref, ivec2(m, 0), 0).xy + dl;
    r2 = dot(z, z);
    if (r2 > 1e6) break;
    if (m >= u_period || r2 < dot(dl, dl)){ dl = z; m = 0; }
  }
  if (i >= u_maxit) return vec3(0.002, 0.004, 0.012);
  float lz = 0.5 * log(r2);
  float nu = float(i) + 1.0 - log(max(lz, 1e-6)) / log(2.0);
  float log_dz = 0.5 * log(max(dot(dz, dz), 1e-36)) + log_dz_scale;
  float log_dpx = 0.5 * log(r2) + log(max(lz, 1e-6)) - log_dz - log(max(u_scale, 1e-36));
  float dpx = exp(clamp(log_dpx, -20.0, 20.0));
  // Deep obsidian-jewel palette with rich spiral contrast and delicate golden filaments
  float t = 0.92 * log(nu + 1.0) + u_phase;
  vec3 base = grad(t);
  float wave = 0.5 + 0.5 * sin(nu * 0.22);
  float body = smoothstep(85.0, 0.6, dpx);
  // Filament peaks sharply near boundary without flooding dense regions into white
  float fil = pow(clamp(1.0 / (1.0 + dpx * 1.15), 0.0, 1.0), 0.85);
  float edge = exp(-dpx * 2.4) * smoothstep(0.0, 0.08, dpx);
  vec3 c = base * (0.04 + 0.34 * body * (0.72 + 0.28 * wave) + 0.42 * fil);
  c += mix(base, vec3(1.0, 0.86, 0.58), 0.55) * edge * u_glow * 0.62;
  return c;
}
void main(){
  vec3 acc = vec3(0.0);
  int n = u_ss;
  for (int a = 0; a < n; a++) for (int b = 0; b < n; b++){
    vec2 o = (vec2(a, b) + 0.5) / float(n) - 0.5;
    acc += sample_px(gl_FragCoord.xy + o);
  }
  acc /= float(n * n);
  float m = 1.0;
  if (u_mask_soft > 0.0) m = smoothstep(u_mask_y - u_mask_soft, u_mask_y + u_mask_soft, gl_FragCoord.y);
  frag = vec4(acc * u_alpha * m, 1.0);
}
"""


# ---------------------------------------------------------------------------- matrices
def ortho_px():
    """Map pixel coords (x right, y down, origin top-left) to NDC."""
    m = np.zeros((4, 4), np.float32)
    m[0, 0] = 2.0 / W
    m[1, 1] = -2.0 / H
    m[2, 2] = 1.0
    m[0, 3] = -1.0
    m[1, 3] = 1.0
    m[3, 3] = 1.0
    return m


def perspective(fovy, aspect, near, far):
    f = 1.0 / math.tan(fovy / 2)
    m = np.zeros((4, 4), np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye, target, up):
    eye, target, up = map(lambda v: np.asarray(v, np.float64), (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m.astype(np.float32)


def gl_mat(m):
    return np.ascontiguousarray(m.T, dtype=np.float32).tobytes()


# ---------------------------------------------------------------------------- text
@lru_cache(maxsize=64)
def _font(path, size, weight=None, index=0):
    f = ImageFont.truetype(path, size, index=index)
    if weight is not None:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


def render_text(text, path=F_SANS, size=44, color=(255, 255, 255), weight=None, spacing=0.0,
                shadow=0.65, glow=0.0, index=0, pad=None):
    """Return premultiplied RGBA uint8 array for a single line of text."""
    font = _font(path, size, weight, index)
    pad = pad if pad is not None else int(size * 0.6)
    # measure with manual letter spacing
    advs = [font.getlength(ch) for ch in text]
    width = int(sum(advs) + spacing * max(0, len(text) - 1)) + 2 * pad
    asc, desc = font.getmetrics()
    height = asc + desc + 2 * pad
    img = Image.new("L", (max(1, width), height), 0)
    d = ImageDraw.Draw(img)
    x = pad
    for ch, a in zip(text, advs):
        d.text((x, pad), ch, font=font, fill=255)
        x += a + spacing
    return _compose(img, color, shadow, glow, size)


def _compose(mask_img, color, shadow, glow, size):
    a = np.asarray(mask_img, np.float32) / 255.0
    out = np.zeros(a.shape + (4,), np.float32)
    if shadow > 0:
        sh = mask_img.filter(ImageFilter.GaussianBlur(max(2, size * 0.08)))
        sh = np.roll(np.asarray(sh, np.float32) / 255.0, max(1, size // 22), axis=0)
        sh = np.clip(sh * 1.6, 0, 1) * shadow
        out[..., 3] = sh
    if glow > 0:
        gl = np.asarray(mask_img.filter(ImageFilter.GaussianBlur(size * 0.25)), np.float32) / 255.0
        gl = np.clip(gl * 1.8, 0, 1) * glow
        col = np.array(color, np.float32) / 255.0
        out[..., :3] = out[..., :3] * (1 - gl[..., None]) + col * gl[..., None]
        out[..., 3] = out[..., 3] * (1 - gl) + gl
    col = np.array(color, np.float32) / 255.0
    out[..., :3] = out[..., :3] * (1 - a[..., None]) + col * a[..., None]
    out[..., 3] = out[..., 3] * (1 - a) + a
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


MATH_IT = {c: chr(0x1D44E + i) for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}
MATH_IT["h"] = "\u210E"
GREEK_IT = {"σ": "\U0001D70E", "ρ": "\U0001D70C", "β": "\U0001D6FD", "δ": "\U0001D6FF", "Δ": "\u0394", "θ": "\U0001D703"}


def math_str(s):
    """Convert ascii letters to math italic, keeping digits/operators upright.
    Letters wrapped in {} stay roman, e.g. '{d}x'."""
    out, roman = [], False
    for ch in s:
        if ch == "{":
            roman = True
            continue
        if ch == "}":
            roman = False
            continue
        if not roman and ch in MATH_IT:
            out.append(MATH_IT[ch])
        elif not roman and ch in GREEK_IT:
            out.append(GREEK_IT[ch])
        else:
            out.append(ch)
    return "".join(out)


def render_math(parts, size=64, color=(255, 255, 255), shadow=0.6, glow=0.0):
    """parts: list of tokens. str -> normal; ('_', str) subscript; ('^', str) superscript;
    ('frac', num, den) stacked fraction. Strings are passed through math_str."""
    font = _font(F_MATH, size, None, 1)
    small = _font(F_MATH, int(size * 0.62), None, 1)
    asc, desc = font.getmetrics()
    pad = int(size * 0.8)
    base = pad + asc + int(size * 0.35)
    height = base + desc + pad + int(size * 0.35)
    # layout pass
    ops = []
    x = pad
    for p in parts:
        if isinstance(p, str):
            s = math_str(p)
            ops.append(("t", s, x, 0, font))
            x += font.getlength(s)
        elif p[0] == "_":
            s = math_str(p[1])
            ops.append(("t", s, x + size * 0.02, int(size * 0.28), small))
            x += small.getlength(s) + size * 0.04
        elif p[0] == "^":
            s = math_str(p[1])
            ops.append(("t", s, x + size * 0.02, -int(size * 0.42), small))
            x += small.getlength(s) + size * 0.04
        elif p[0] == "frac":
            n, dd = math_str(p[1]), math_str(p[2])
            fw = max(font.getlength(n), font.getlength(dd)) + size * 0.2
            ops.append(("t", n, x + (fw - font.getlength(n)) / 2, -int(size * 0.62), font))
            ops.append(("t", dd, x + (fw - font.getlength(dd)) / 2, int(size * 0.62), font))
            ops.append(("bar", x, fw))
            x += fw + size * 0.12
    width = int(x + pad)
    img = Image.new("L", (width, height), 0)
    d = ImageDraw.Draw(img)
    for op in ops:
        if op[0] == "t":
            _, s, ox, dy, f = op
            fa, _ = f.getmetrics()
            d.text((ox, base - fa + dy), s, font=f, fill=255)
        else:
            _, ox, fw = op
            yb = base - int(size * 0.27)
            d.rectangle([ox, yb, ox + fw, yb + max(2, size // 22)], fill=255)
    return _compose(img, color, shadow, glow, size)


# ---------------------------------------------------------------------------- GFX
class GFX:
    def __init__(self):
        self.ctx = ctx = moderngl.create_standalone_context(require=430)
        self.renderer = ctx.info["GL_RENDERER"]
        ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        # targets
        self.ms_rb = ctx.renderbuffer((W, H), 4, samples=8, dtype="f2")
        self.fbo_ms = ctx.framebuffer([self.ms_rb])
        self.scene_tex = self._tex((W, H), "f2")
        self.fbo_scene = ctx.framebuffer([self.scene_tex])
        self.final_tex = ctx.texture((W, H), 4)
        self.fbo_final = ctx.framebuffer([self.final_tex])
        self.ms_final = ctx.renderbuffer((W, H), 4, samples=4)
        self.fbo_ms_final = ctx.framebuffer([self.ms_final])
        self.blooms = []
        w, h = W // 2, H // 2
        for _ in range(6):
            t = self._tex((w, h), "f2")
            self.blooms.append((t, ctx.framebuffer([t]), (w, h)))
            w, h = max(1, w // 2), max(1, h // 2)
        self.ups = []
        for t, _, (w, h) in self.blooms[:-1]:
            u = self._tex((w, h), "f2")
            self.ups.append((u, ctx.framebuffer([u]), (w, h)))
        self.den_tex = self._tex((W, H), "f4", nearest=True)
        self.fbo_den = ctx.framebuffer([self.den_tex])
        self.acc = [self._tex((W, H), "f2") for _ in range(2)]
        self.fbo_acc = [ctx.framebuffer([t]) for t in self.acc]
        self.acc_i = 0
        # programs
        self.p_line = ctx.program(vertex_shader=LINE_VS, geometry_shader=LINE_GS, fragment_shader=LINE_FS)
        self.p_point = ctx.program(vertex_shader=POINT_VS, fragment_shader=POINT_FS)
        self.p_sprite = ctx.program(vertex_shader=SPRITE_VS, fragment_shader=SPRITE_FS)
        self.p_bg = ctx.program(vertex_shader=QUAD_VS, fragment_shader=BG_FS)
        self.p_down = ctx.program(vertex_shader=QUAD_VS, fragment_shader=DOWN_FS)
        self.p_up = ctx.program(vertex_shader=QUAD_VS, fragment_shader=UP_FS)
        self.p_post = ctx.program(vertex_shader=QUAD_VS, fragment_shader=POST_FS)
        self.p_den = ctx.program(vertex_shader=DENSITY_VS, fragment_shader=DENSITY_FS)
        self.p_colorize = ctx.program(vertex_shader=QUAD_VS, fragment_shader=COLORIZE_FS)
        self.p_decay = ctx.program(vertex_shader=QUAD_VS, fragment_shader=DECAY_FS)
        self.p_copy = ctx.program(vertex_shader=QUAD_VS, fragment_shader=COPY_FS)
        self.p_mandel = ctx.program(vertex_shader=QUAD_VS, fragment_shader=MANDEL_FS)
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32)
        self.quad_vbo = ctx.buffer(quad.tobytes())
        self.vao_cache = {}
        uq = np.array([0, 0, 1, 0, 0, 1, 1, 1], np.float32)
        self.unit_vbo = ctx.buffer(uq.tobytes())
        self.vao_sprite = ctx.vertex_array(self.p_sprite, [(self.unit_vbo, "2f", "in_pos")])
        self.line_vbo = ctx.buffer(reserve=64 * 1024 * 1024, dynamic=True)
        self.vao_line = ctx.vertex_array(self.p_line, [(self.line_vbo, "3f 4f", "in_pos", "in_col")])
        self.point_vbo = ctx.buffer(reserve=16 * 1024 * 1024, dynamic=True)
        self.vao_point = ctx.vertex_array(self.p_point, [(self.point_vbo, "3f 4f 1f", "in_pos", "in_col", "in_size")])
        self.den_vbo = ctx.buffer(reserve=128 * 1024 * 1024, dynamic=True)
        self.vao_den = ctx.vertex_array(self.p_den, [(self.den_vbo, "2f", "in_rx")])
        self.tex_cache = {}
        self.ref_tex = None
        self.ortho = ortho_px()
        self.p_line["u_res"].value = (W, H)
        self.p_sprite["u_res"].value = (W, H)
        self.p_den["u_res"].value = (W, H)

    def _tex(self, size, dtype, nearest=False):
        t = self.ctx.texture(size, 4, dtype=dtype)
        f = moderngl.NEAREST if nearest else moderngl.LINEAR
        t.filter = (f, f)
        t.repeat_x = t.repeat_y = False
        return t

    def quad(self, prog):
        k = id(prog)
        if k not in self.vao_cache:
            self.vao_cache[k] = self.ctx.vertex_array(prog, [(self.quad_vbo, "2f", "in_pos")])
        return self.vao_cache[k]

    # ------------------------------------------------------------ frame setup
    def begin_scene(self, bg=((0.010, 0.014, 0.028), (0.030, 0.040, 0.075)), bg_amt=1.0, t=0.0):
        self.fbo_ms.use()
        self.ctx.viewport = (0, 0, W, H)
        self.ctx.disable(moderngl.BLEND)
        self.p_bg["u_c0"].value = bg[0]
        self.p_bg["u_c1"].value = bg[1]
        self.p_bg["u_time"].value = t
        self.p_bg["u_amt"].value = bg_amt
        self.quad(self.p_bg).render(moderngl.TRIANGLE_STRIP)
        self.additive()

    def additive(self):
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE
        self.ctx.blend_equation = moderngl.FUNC_ADD

    def over(self):
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA

    # ------------------------------------------------------------ primitives
    def lines(self, pos, col, width=2.0, mvp=None, gain=1.0, feather=1.0):
        """pos: (n,2|3) endpoints in pairs, col: (n,4)."""
        n = len(pos)
        if n < 2:
            return
        if pos.shape[1] == 2:
            pos = np.concatenate([pos, np.zeros((n, 1), np.float32)], 1)
        data = np.concatenate([pos.astype(np.float32), col.astype(np.float32)], 1)
        b = data.tobytes()
        if len(b) > self.line_vbo.size:
            self.line_vbo.orphan(len(b) * 2)
        else:
            self.line_vbo.orphan()
        self.line_vbo.write(b)
        self.p_line["u_mvp"].write(gl_mat(mvp if mvp is not None else self.ortho))
        self.p_line["u_width"].value = width
        self.p_line["u_feather"].value = feather
        self.p_line["u_gain"].value = gain
        self.vao_line.render(moderngl.LINES, vertices=n)

    def polyline(self, pts, col, width=2.0, mvp=None, gain=1.0, feather=1.0):
        """pts (n,d) strip; col (n,4) or (4,)."""
        pts = np.asarray(pts, np.float32)
        if len(pts) < 2:
            return
        col = np.asarray(col, np.float32)
        if col.ndim == 1:
            col = np.broadcast_to(col, (len(pts), 4))
        idx = np.repeat(np.arange(len(pts)), 2)[1:-1]
        self.lines(pts[idx], col[idx], width, mvp, gain, feather)

    def points(self, pos, col, size=6.0, sizes=None, mvp=None, gain=1.0, hard=0.0):
        n = len(pos)
        if n == 0:
            return
        if pos.shape[1] == 2:
            pos = np.concatenate([pos, np.zeros((n, 1), np.float32)], 1)
        col = np.asarray(col, np.float32)
        if col.ndim == 1:
            col = np.broadcast_to(col, (n, 4))
        sz = np.ones((n, 1), np.float32) if sizes is None else np.asarray(sizes, np.float32).reshape(n, 1)
        data = np.concatenate([pos.astype(np.float32), col, sz], 1)
        b = data.tobytes()
        if len(b) > self.point_vbo.size:
            self.point_vbo.orphan(len(b) * 2)
        else:
            self.point_vbo.orphan()
        self.point_vbo.write(b)
        self.p_point["u_mvp"].write(gl_mat(mvp if mvp is not None else self.ortho))
        self.p_point["u_size"].value = size
        self.p_point["u_gain"].value = gain
        self.p_point["u_hard"].value = hard
        self.vao_point.render(moderngl.POINTS, vertices=n)

    def dashed(self, a, b, col, width=1.5, dash=10, gap=8, gain=1.0):
        a, b = np.array(a, np.float32), np.array(b, np.float32)
        L = float(np.linalg.norm(b - a))
        if L < 1:
            return
        d = (b - a) / L
        s = np.arange(0, L, dash + gap)
        e = np.minimum(s + dash, L)
        pts = np.empty((len(s) * 2, 2), np.float32)
        pts[0::2] = a + d * s[:, None]
        pts[1::2] = a + d * e[:, None]
        self.lines(pts, np.broadcast_to(np.asarray(col, np.float32), (len(pts), 4)), width, gain=gain)

    # ------------------------------------------------------------ sprites (text)
    def texture_for(self, key, maker):
        if key not in self.tex_cache:
            arr = maker()
            h, w = arr.shape[:2]
            tex = self.ctx.texture((w, h), 4, arr.tobytes())
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            tex.build_mipmaps()
            self.tex_cache[key] = (tex, w, h)
        return self.tex_cache[key]

    def sprite(self, entry, x, y, alpha=1.0, scale=1.0, anchor=(0.5, 0.5), rot=0.0, tint=(1, 1, 1)):
        if alpha <= 0.003:
            return
        tex, w, h = entry
        sw, sh = w * scale, h * scale
        self.p_sprite["u_rect"].value = (x - anchor[0] * sw, y - anchor[1] * sh, sw, sh)
        self.p_sprite["u_alpha"].value = float(min(1.0, alpha))
        self.p_sprite["u_rot"].value = rot
        self.p_sprite["u_tint"].value = tint
        tex.use(0)
        self.p_sprite["u_tex"].value = 0
        self.vao_sprite.render(moderngl.TRIANGLE_STRIP)

    def text(self, s, x, y, size=44, path=F_SANS, color=(255, 255, 255), alpha=1.0, anchor=(0.5, 0.5),
             weight=None, spacing=0.0, shadow=0.65, glow=0.0, scale=1.0, index=0):
        e = self.texture_for(("t", s, size, path, color, weight, spacing, shadow, glow, index),
                             lambda: render_text(s, path, size, color, weight, spacing, shadow, glow, index))
        self.sprite(e, x, y, alpha, scale, anchor)
        return e

    def math(self, key, parts, x, y, size=64, color=(255, 255, 255), alpha=1.0, anchor=(0.5, 0.5),
             scale=1.0, glow=0.0):
        e = self.texture_for(("m", key, size, color, glow), lambda: render_math(parts, size, color, glow=glow))
        self.sprite(e, x, y, alpha, scale, anchor)
        return e

    # ------------------------------------------------------------ density (bifurcation)
    def density_begin(self):
        self.fbo_den.use()
        self.ctx.viewport = (0, 0, W, H)
        self.fbo_den.clear(0, 0, 0, 0)
        self.additive()

    def density_points(self, r, x, view, rect, lb, warp, reveal):
        data = np.empty((len(r), 2), np.float32)
        data[:, 0] = r
        data[:, 1] = x
        b = data.tobytes()
        if len(b) > self.den_vbo.size:
            self.den_vbo.orphan(len(b) * 2)
        else:
            self.den_vbo.orphan()
        self.den_vbo.write(b)
        p = self.p_den
        p["u_view"].value = view
        p["u_rect"].value = rect
        p["u_lb"].value = lb
        p["u_warp"].value = warp
        p["u_reveal"].value = reveal
        self.vao_den.render(moderngl.POINTS, vertices=len(r))

    def density_resolve(self, k, gain):
        self.fbo_ms.use()
        self.ctx.viewport = (0, 0, W, H)
        self.additive()
        self.den_tex.use(0)
        self.p_colorize["u_den"].value = 0
        self.p_colorize["u_k"].value = k
        self.p_colorize["u_gain"].value = gain
        self.quad(self.p_colorize).render(moderngl.TRIANGLE_STRIP)

    # ------------------------------------------------------------ accumulation buffer
    def acc_reset(self):
        for f in self.fbo_acc:
            f.clear(0, 0, 0, 1)

    def acc_begin(self, decay):
        src = self.acc[self.acc_i]
        self.acc_i ^= 1
        self.fbo_acc[self.acc_i].use()
        self.ctx.viewport = (0, 0, W, H)
        self.ctx.disable(moderngl.BLEND)
        src.use(0)
        self.p_decay["u_src"].value = 0
        self.p_decay["u_decay"].value = decay
        self.quad(self.p_decay).render(moderngl.TRIANGLE_STRIP)
        self.additive()

    def acc_draw(self, gain):
        self.fbo_ms.use()
        self.ctx.viewport = (0, 0, W, H)
        self.additive()
        self.acc[self.acc_i].use(0)
        self.p_copy["u_src"].value = 0
        self.p_copy["u_gain"].value = gain
        self.quad(self.p_copy).render(moderngl.TRIANGLE_STRIP)

    # ------------------------------------------------------------ mandelbrot
    def set_reference(self, orbit):
        arr = np.zeros((len(orbit), 4), np.float32)
        arr[:, 0] = orbit.real
        arr[:, 1] = orbit.imag
        self.ref_tex = self.ctx.texture((len(orbit), 1), 4, arr.tobytes(), dtype="f4")
        self.ref_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.ref_period = len(orbit) - 1

    def mandel(self, view, ref_c, maxit, alpha=1.0, phase=0.0, ss=2, vp=(0, 0, W, H),
               mask_y=0.0, mask_soft=0.0, glow=1.0):
        center, scale, angle = view
        dc0 = center - ref_c
        p = self.p_mandel
        self.fbo_ms.use()
        self.ctx.viewport = vp
        self.additive()
        p["u_dc0"].value = (float(dc0.real), float(dc0.imag))
        p["u_scale"].value = float(scale)
        p["u_rot"].value = (math.cos(angle), math.sin(angle))
        p["u_vp"].value = tuple(float(v) for v in vp)
        self.ref_tex.use(0)
        p["u_ref"].value = 0
        p["u_period"].value = self.ref_period
        p["u_maxit"].value = int(maxit)
        p["u_alpha"].value = alpha
        p["u_phase"].value = phase
        p["u_ss"].value = ss
        p["u_mask_y"].value = mask_y
        p["u_mask_soft"].value = mask_soft
        p["u_glow"].value = glow
        self.quad(p).render(moderngl.TRIANGLE_STRIP)
        self.ctx.viewport = (0, 0, W, H)

    # ------------------------------------------------------------ post
    def post(self, exposure=1.0, bloom=0.6, vignette=0.55, grain=0.035, fade=1.0, chroma=0.0,
             flash=0.0, seed=0.0, thresh=0.6):
        ctx = self.ctx
        ctx.copy_framebuffer(self.fbo_scene, self.fbo_ms)
        ctx.disable(moderngl.BLEND)
        src = self.scene_tex
        for i, (tex, fbo, (w, h)) in enumerate(self.blooms):
            fbo.use()
            ctx.viewport = (0, 0, w, h)
            src.use(0)
            self.p_down["u_src"].value = 0
            self.p_down["u_texel"].value = (1.0 / src.width, 1.0 / src.height)
            self.p_down["u_thresh"].value = thresh if i == 0 else 0.0
            self.quad(self.p_down).render(moderngl.TRIANGLE_STRIP)
            src = tex
        src = self.blooms[-1][0]
        for i in range(len(self.ups) - 1, -1, -1):
            u, fbo, (w, h) = self.ups[i]
            fbo.use()
            ctx.viewport = (0, 0, w, h)
            src.use(0)
            self.blooms[i][0].use(1)
            self.p_up["u_src"].value = 0
            self.p_up["u_add"].value = 1
            self.p_up["u_texel"].value = (0.5 / src.width, 0.5 / src.height)
            self.quad(self.p_up).render(moderngl.TRIANGLE_STRIP)
            src = u
        self.fbo_ms_final.use()
        ctx.viewport = (0, 0, W, H)
        self.scene_tex.use(0)
        src.use(1)
        p = self.p_post
        p["u_scene"].value = 0
        p["u_bloom"].value = 1
        p["u_exposure"].value = exposure
        p["u_bloom_amt"].value = bloom
        p["u_vignette"].value = vignette
        p["u_grain"].value = grain
        p["u_seed"].value = seed
        p["u_fade"].value = fade
        p["u_chroma"].value = chroma
        p["u_flash"].value = flash
        self.quad(p).render(moderngl.TRIANGLE_STRIP)
        self.over()  # overlays are drawn next in premultiplied-alpha mode

    def overlay_lines(self, *a, **k):
        """Draw crisp LDR lines in the overlay pass (after post)."""
        self.lines(*a, **k)

    def finish(self):
        self.ctx.copy_framebuffer(self.fbo_final, self.fbo_ms_final)
        return self.fbo_final.read(components=3, alignment=1)
