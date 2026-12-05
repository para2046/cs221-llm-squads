"""Forces and roles figure (1920x1080 PNG) for slides, demo page and README.

Portraits are cut from the report's Figure 2 (report_final/fig_tactical_roles.jpg), so the slides, demo page and
report share one illustration style: ours teal/blue, enemy orange, as in Figure 2.
Stats follow the unit table given to every agent (StarCraft II values, as listed in smac_llm/text_env.py) and the SMACv2 protoss 5v5 config
(external/smacv2/smacv2/examples/configs/sc2_gen_protoss.yaml).
usage: python scripts/build_roles_figure.py OUT.png
"""
import sys

from PIL import Image, ImageDraw, ImageFont

FIG2 = "report_final/fig_tactical_roles.jpg"
W, H = 1920, 1080
GROUND, PANEL, LINE, INK, SOFT, MUTED = (11, 16, 24), (18, 26, 38), (36, 50, 74), (223, 231, 241), (195, 207, 222), (135, 150, 171)
TEAL, ORANGE, RED, BLUE, SHIELD, HP = (67, 209, 200), (242, 162, 58), (235, 80, 70), (90, 150, 255), (79, 195, 255), (111, 220, 140)

ROLES = [
    dict(name="Zealot", job="Melee front line", share="45%", ours=(712, 440, 812, 540), enemy=(1014, 628, 1114, 722), trim=0.82,
         hp=100, sh=50, rng=0.1, rng_txt="melee", spd=2.25,
         lines=["Must walk up to its target", "before it can hit. Two blades,", "8 damage each per attack."]),
    dict(name="Stalker", job="Ranged damage", share="45%", ours=(445, 322, 565, 440), enemy=(1012, 425, 1112, 520), trim=0.82,
         hp=80, sh=80, rng=6, rng_txt="6", spd=2.95,
         lines=["Fastest unit; shoots from range 6.", "Outranges zealots, but has less", "health than a zealot."]),
    dict(name="Colossus", job="Heavy, area damage", share="10%", ours=(160, 302, 325, 520), enemy=(1150, 330, 1315, 548), trim=0.82,
         hp=200, sh=150, rng=7, rng_txt="7", spd=2.25,
         lines=["Most health and shield, longest", "range. Its beam also hits every", "enemy along a short line."]),
]


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for d in ["/usr/share/fonts/dejavu/", "/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu-sans-fonts/"]:
        try:
            return ImageFont.truetype(d + name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def portrait(box, size, w, h):
    """Cut one unit from Figure 2 at a common on-screen size per unit type.

    box is the unit's tight bounding box (with its ground ring) in Figure 2; size is the unit's height as a fraction
    of the tile, the same for ours and the enemy, so colossus > stalker > zealot and both teams match. The source
    window around the unit is scaled with it, so the tile keeps Figure 2's own ground as background."""
    from PIL import ImageFilter
    src = Image.open(FIG2).convert("RGB")
    x0, y0, x1, y1 = box
    sc = min(size * h / (y1 - y0), 0.94 * w / (x1 - x0))   # tile pixels per source pixel; fit height and width
    ww, wh = w / sc, h / sc                         # source window
    cx, bottom = (x0 + x1) / 2, y1 + 0.05 * wh      # unit centred, standing near the bottom
    win = (cx - ww / 2, bottom - wh, cx + ww / 2, bottom)
    win = tuple(round(v) for v in win)
    im = clean(src.crop(win), (x0 - win[0], y0 - win[1], x1 - win[0], y1 - win[1])).resize((w, h), Image.LANCZOS)
    return im.filter(ImageFilter.UnsharpMask(2, 60, 2))


def clean(im, keep):
    """Paint out Figure 2's labels, health bars, arrows and neighbouring units outside the unit's own box:
    bright pixels there are masked and filled by diffusion from the dark ground around them."""
    import numpy as np
    from PIL import ImageFilter
    a = np.asarray(im, dtype=np.float32)
    bright = a.max(axis=2) > 85
    k = np.zeros(bright.shape, bool)
    k[max(0, keep[1] - 2):keep[3] + 3, max(0, keep[0] - 2):keep[2] + 3] = True
    m = Image.fromarray(((bright & ~k) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7))
    m = np.asarray(m) > 0
    m &= ~k
    out = a.copy()
    out[m] = a[~m].mean(axis=0)
    for _ in range(400):                                  # diffuse: masked pixels take their neighbours' mean
        b = (np.roll(out, 1, 0) + np.roll(out, -1, 0) + np.roll(out, 1, 1) + np.roll(out, -1, 1)) / 4
        out[m] = b[m]
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def meter(d, x, y, w, label, frac, txt, col):
    d.text((x, y), label, fill=MUTED, font=font(17))
    bx = x + 130
    d.rounded_rectangle((bx, y + 4, bx + w, y + 18), 4, fill=(8, 12, 18), outline=LINE)
    d.rounded_rectangle((bx, y + 4, bx + max(6, int(w * frac)), y + 18), 4, fill=col)
    d.text((bx + w + 12, y - 1), txt, fill=INK, font=font(17, True))


def main(out):
    im = Image.new("RGB", (W, H), GROUND); d = ImageDraw.Draw(im)
    d.text((60, 40), "Two squads, three roles", fill=TEAL, font=font(46, True))
    d.text((60, 104), "SMACv2 protoss 5v5 on a 32 × 32 map. Each side gets five units drawn from three types; "
                      "both sides get the same types.", fill=SOFT, font=font(22))
    # sides
    for x, col, head, sub in [(60, TEAL, "Our squad", "5 Gemma 4 E4B agents, one per unit"),
                              (990, ORANGE, "Enemy", "StarCraft II built-in AI, difficulty 7")]:
        d.rounded_rectangle((x, 152, x + 870, 214), 10, fill=PANEL, outline=col, width=2)
        d.ellipse((x + 20, 172, x + 42, 194), fill=col)
        d.text((x + 58, 164), head, fill=INK, font=font(26, True))
        d.text((x + 58 + d.textlength(head, font=font(26, True)) + 18, 171), sub, fill=SOFT, font=font(19))
    cw, cx0, top = 580, 60, 240
    for k, r in enumerate(ROLES):
        x = cx0 + k * (cw + 40)
        d.rounded_rectangle((x, top, x + cw, 1000), 14, fill=PANEL, outline=LINE, width=2)
        d.text((x + 24, top + 18), r["name"], fill=INK, font=font(36, True))
        d.text((x + 24 + d.textlength(r["name"], font=font(36, True)) + 16, top + 32), r["job"], fill=TEAL, font=font(21, True))
        pw, ph = (cw - 64) // 2, 360
        for j, (key, col, lab) in enumerate([(r["ours"], TEAL, "ours"), (r["enemy"], ORANGE, "enemy")]):
            px = x + 24 + j * (pw + 16); py = top + 80
            im.paste(portrait(key, r["trim"], pw, ph), (px, py))
            d.rectangle((px, py, px + pw - 1, py + ph - 1), outline=col, width=3)
            d.rounded_rectangle((px + 8, py + 8, px + 8 + d.textlength(lab, font=font(16, True)) + 16, py + 34), 5, fill=(7, 11, 17))
            d.text((px + 16, py + 11), lab, fill=col, font=font(16, True))
        y = top + 470
        meter(d, x + 24, y, 300, "Health", r["hp"] / 200, str(r["hp"]), HP)
        meter(d, x + 24, y + 36, 300, "Shield", r["sh"] / 150, str(r["sh"]), SHIELD)
        meter(d, x + 24, y + 72, 300, "Range", r["rng"] / 7, r["rng_txt"], ORANGE)
        meter(d, x + 24, y + 108, 300, "Speed", r["spd"] / 2.95, str(r["spd"]), (180, 160, 255))
        for j, t in enumerate(r["lines"]):
            d.text((x + 24, y + 156 + j * 30), t, fill=INK, font=font(21))
        d.text((x + 24, y + 156 + 3 * 30 + 6), f"{r['share']} of unit slots on each side", fill=MUTED, font=font(17))
    d.text((60, 1022), "Unit art: the illustration of Figure 2 in the report. Stats: StarCraft II unit values (health / shield, "
                       "attack range, speed in game units). Damage hits shields first; shields regenerate, health does not.",
           fill=MUTED, font=font(17))
    im.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "artifacts/final_demo/roles.png")
