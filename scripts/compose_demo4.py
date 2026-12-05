"""2x2 composite of the four real-SC2 demo renders (artifacts/final_demo/sc2/{a,b,c,d}.mp4) for the slides / final video.

Each tile: label bar (model, result) over the replay video; shorter games hold their last frame with a WIN/LOSS banner.
usage: python scripts/compose_demo4.py SCENARIO [OUT.mp4]
"""
import sys

import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

D = "artifacts/final_demo/sc2"
TILES = [("a", "Base 4B (untrained)", "LOSS"), ("b", "Distilled from self-improving 31B", "WIN"),
         ("c", "Distilled + MAPPO", "WIN"), ("d", "Self-planning 4B", "WIN")]
T, BAR, FPS = 520, 52, 16           # tile video size, label bar height
GROUND, LINE, INK, ALLY, ENEMY, GOOD, BAD = (11, 16, 24), (36, 50, 74), (223, 231, 241), (67, 209, 200), (242, 162, 58), (111, 220, 140), (255, 107, 94)


def font(size, bold=True):
    for p in ["/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


F1, F2, F3 = font(22), font(18), font(46)


def bar(label, result):
    im = Image.new("RGB", (T, BAR), GROUND)
    d = ImageDraw.Draw(im)
    d.text((14, 13), label, fill=ALLY, font=F1)
    c = GOOD if result == "WIN" else BAD
    w = d.textlength(result, font=F2)
    d.rounded_rectangle((T - w - 34, 10, T - 10, BAR - 10), 6, outline=c, width=2)
    d.text((T - w - 22, 15), result, fill=c, font=F2)
    return np.asarray(im)


def banner(frame, result):
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im, "RGBA")
    c = GOOD if result == "WIN" else BAD
    w = d.textlength(result, font=F3)
    x0, y0 = (T - w) / 2 - 28, T / 2 - 44
    d.rounded_rectangle((x0, y0, x0 + w + 56, y0 + 88), 10, fill=(7, 11, 17, 200), outline=c + (255,), width=3)
    d.text((x0 + 28, y0 + 16), result, fill=c, font=F3)
    return np.asarray(im)


def main():
    scen = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else f"{D}/demo4_{scen}_2x2.mp4"
    vids = []
    for k, label, res in TILES:
        fr = [np.asarray(Image.fromarray(f[..., :3]).resize((T, T), Image.LANCZOS)) for f in iio.mimread(f"{D}/{k}.mp4", memtest=False)]
        vids.append((fr, bar(label, res), res))
    n = max(len(v[0]) for v in vids) + 2 * FPS
    gap = 8
    W = 2 * T + 3 * gap
    H = 2 * (T + BAR) + 3 * gap + 56
    head = Image.new("RGB", (W, 56), GROUND)
    d = ImageDraw.Draw(head)
    d.text((gap + 6, 14), f"Same map ({scen}), identical spawns", fill=INK, font=F1)
    t = "ours = red in the video   enemy = blue"
    d.text((W - d.textlength(t, font=F2) - gap - 6, 18), t, fill=(135, 150, 171), font=F2)
    head = np.asarray(head)
    w = iio.get_writer(out, fps=FPS, codec="libx264", quality=7, macro_block_size=8, pixelformat="yuv420p")
    for i in range(n):
        canvas = np.empty((H, W, 3), np.uint8); canvas[:] = LINE
        canvas[:56] = head
        for j, (fr, b, res) in enumerate(vids):
            r, c = divmod(j, 2)
            x, y = gap + c * (T + gap), 56 + gap + r * (T + BAR + gap)
            f = fr[min(i, len(fr) - 1)]
            if i >= len(fr):
                f = banner(f, res)
            canvas[y:y + BAR, x:x + T] = b
            canvas[y + BAR:y + BAR + T, x:x + T] = f
        w.append_data(canvas)
    w.close()
    print("wrote", out, n, "frames", f"{W}x{H}")


if __name__ == "__main__":
    main()
