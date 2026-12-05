"""
animate_digits.py — paints a picture out of digits 0-9 and animates it in.

  python animate_digits.py                    # built-in "starry night" style sky
  python animate_digits.py photo.jpg          # use any image
  python animate_digits.py photo.jpg --gif    # save out.gif instead of showing

Needs: pip install numpy pillow matplotlib
"""
import sys, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

# ---------------- settings ----------------
COLS   = 110      # digits per row
CELL_W = 11       # glyph size in pixels
CELL_H = 16
INTRO  = 3.0      # seconds for the reveal
HOLD   = 2.0      # seconds to hold at the end
FPS    = 30
DIGITS = [0, 1, 2, 3, 4, 5, 7, 8, 9]   # no 6

# ---------------- glyph atlas ----------------
def make_glyphs():
    path = os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSansMono-Bold.ttf")
    font = ImageFont.truetype(path, CELL_H - 2)
    glyphs = np.zeros((10, CELL_H, CELL_W), np.float32)
    for d in range(10):
        im = Image.new("L", (CELL_W, CELL_H), 0)
        ImageDraw.Draw(im).text((CELL_W / 2, CELL_H / 2), str(d), 255, font=font, anchor="mm")
        glyphs[d] = np.asarray(im) / 255.0
    return glyphs

# ---------------- source image ----------------
def starry_sky(w=640, h=400):
    """Procedural Van-Gogh-ish sky: swirls, glowing stars, a moon, dark hills."""
    y, x = np.mgrid[0:h, 0:w] / h
    rng = np.random.default_rng(3)
    v = 0.25 + 0.15 * np.sin(6 * x + 3 * np.sin(4 * y))            # base swirl
    for cx, cy, r in [(0.55, 0.35, 0.22), (0.95, 0.30, 0.18)]:      # big spirals
        dx, dy = x - cx, y - cy
        d, a = np.hypot(dx, dy), np.arctan2(dy, dx)
        v += 0.25 * np.exp(-((d - r) ** 2) / 0.004) * (0.6 + 0.4 * np.sin(a * 3 + d * 30))
    for _ in range(14):                                             # stars
        sx, sy = rng.uniform(0, w / h), rng.uniform(0, 0.6)
        v += 0.9 * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / 0.0025)
    v += 1.2 * np.exp(-((x - 1.45) ** 2 + (y - 0.15) ** 2) / 0.006)  # moon
    hills = y > 0.72 + 0.06 * np.sin(5 * x) + 0.03 * np.sin(13 * x)
    v[hills] *= 0.25
    v = np.clip(v, 0, 1)
    # colour: deep blue -> cyan -> yellow as brightness rises
    rgb = np.stack([v ** 2.2, 0.25 + 0.7 * v ** 1.3, 0.55 + 0.4 * (1 - v ** 3)], -1)
    rgb[hills] = rgb[hills] * [0.4, 0.5, 0.6]
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))

def load_source():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    return Image.open(args[0]).convert("RGB") if args else starry_sky()

# ---------------- build the digit grid ----------------
glyphs = make_glyphs()
src = load_source()
ROWS = int(COLS * src.height / src.width * CELL_W / CELL_H)
col = np.asarray(src.resize((COLS, ROWS), Image.LANCZOS), np.float32) / 255.0
lum = col @ np.array([0.299, 0.587, 0.114])
level = np.clip((lum - lum.min()) / (np.ptp(lum) + 1e-9) * (len(DIGITS) - 0.01), 0, len(DIGITS) - 1).astype(int)
digit = np.array(DIGITS)[level]

# boost colour so dim digits still read as blue
col = np.clip(col / (col.max(-1, keepdims=True) + 1e-6) * (0.35 + 0.65 * lum[..., None]) * 1.4, 0, 1)

# reveal order: bright cells (stars) first, with noise for a sparkly fill-in
rng = np.random.default_rng(0)
appear = (1 - lum / lum.max()) * 0.7 + rng.random(lum.shape) * 0.3   # 0..1

# a tiled glyph layer for every cell: shape (ROWS*CELL_H, COLS*CELL_W)
mask = glyphs[digit].transpose(0, 2, 1, 3).reshape(ROWS * CELL_H, COLS * CELL_W)
col_big = np.repeat(np.repeat(col, CELL_H, 0), CELL_W, 1)
bg = np.array([0.02, 0.03, 0.12])

def frame(t, tr=1e9):
    """Image at time t (seconds). Landed digits are drawn in one go;
    digits still in the air drop from above, overshoot and bounce into place."""
    p = np.clip((t / INTRO - appear) * 5, 0, 1)                 # per-cell progress
    flick = 0.85 + 0.15 * np.sin(t * 5 + appear * 40)           # twinkle
    landed = (p >= 1) * flick
    a = np.repeat(np.repeat(landed, CELL_H, 0), CELL_W, 1)[..., None]
    img = bg + (col_big - bg) * mask[..., None] * a + col_big * 0.16 * a
    H, W = img.shape[:2]
    s = 2.2
    for r, c in zip(*np.nonzero((p > 0) & (p < 1))):            # digits in flight
        q = p[r, c] - 1
        e = 1 + q * q * ((s + 1) * q + s)                         # back-out ease
        y = int(r * CELL_H - (1 - e) * 60)
        if y < -CELL_H or y >= H:
            continue
        g = glyphs[digit[r, c] if p[r, c] > 0.7 else DIGITS[rng.integers(len(DIGITS))]]
        y0, y1 = max(y, 0), min(y + CELL_H, H)
        x0 = c * CELL_W
        colr = np.ones(3) if p[r, c] > 0.85 else col[r, c]
        alpha = min(1, p[r, c] * 2.5)
        img[y0:y1, x0:x0 + CELL_W] = np.maximum(img[y0:y1, x0:x0 + CELL_W],
            g[y0 - y:y1 - y, :, None] * colr * alpha)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)

# ---------------- run ----------------
if "--gif" in sys.argv:
    out = "out.gif"
    n = int((INTRO + HOLD) * FPS)
    imgs = [Image.fromarray(frame(i / FPS)) for i in range(n)]
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=1000 // FPS, loop=0)
    print("saved", out)
else:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    fig = plt.figure(figsize=(COLS * CELL_W / 100, ROWS * CELL_H / 100), facecolor="black")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    im = ax.imshow(frame(0), interpolation="nearest")
    anim = FuncAnimation(fig, lambda i: [im.set_data(frame(i / FPS))],
                         interval=1000 / FPS, cache_frame_data=False)
    plt.show()
