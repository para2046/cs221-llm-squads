"""Forces and roles figure (1920x1080 PNG) for slides, demo page and README.

Portraits are real StarCraft II renders cut from replays (render_replay_sync.py at 2880x2880, fixed camera;
crops in /scratch/users/para2046/cs221_runs/sprites): ours red, enemy blue, as in the demo video.
Stats follow the unit table given to every agent (StarCraft II values, as listed in smac_llm/text_env.py) and the SMACv2 protoss 5v5 config
(external/smacv2/smacv2/examples/configs/sc2_gen_protoss.yaml).
usage: python scripts/build_roles_figure.py OUT.png
"""
import sys

from PIL import Image, ImageDraw, ImageFont

SP = "/scratch/users/para2046/cs221_runs/sprites/crop_"
W, H = 1920, 1080
GROUND, PANEL, LINE, INK, SOFT, MUTED = (11, 16, 24), (18, 26, 38), (36, 50, 74), (223, 231, 241), (195, 207, 222), (135, 150, 171)
TEAL, ORANGE, RED, BLUE, SHIELD, HP = (67, 209, 200), (242, 162, 58), (235, 80, 70), (90, 150, 255), (79, 195, 255), (111, 220, 140)

ROLES = [
    dict(name="Zealot", job="Melee front line", share="45%", ours="zealot_ours_1_4_18", enemy="zealot_enemy_1_29_18", trim=0.42,
         hp=100, sh=50, rng=0.1, rng_txt="melee", spd=2.25,
         lines=["Must walk up to its target", "before it can hit. Two blades,", "8 damage each per attack."]),
    dict(name="Stalker", job="Ranged damage", share="45%", ours="stalker_ours_1_5_27", enemy="stalker_enemy_1_27_28", trim=0.12,
         hp=80, sh=80, rng=6, rng_txt="6", spd=2.95,
         lines=["Fastest unit; shoots from range 6.", "Outranges zealots, but has less", "health than a zealot."]),
    dict(name="Colossus", job="Heavy, area damage", share="10%", ours="colossus_ours_41_17_18", enemy="colossus_enemy_41_21_21", trim=0.0,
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


def portrait(key, trim, w, h):
    im = Image.open(SP + key + ".png").convert("RGB")
    im = im.crop((0, int(im.height * trim), im.width, im.height))          # zealot crops have empty sky on top
    s = max(w / im.width, h / im.height)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    x0, y0 = (im.width - w) // 2, max(0, im.height - h - int(0.02 * im.height))
    return im.crop((x0, y0, x0 + w, y0 + h))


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
    for x, col, head, sub in [(60, RED, "Our squad", "5 Gemma 4 E4B agents, one per unit · red in StarCraft II"),
                              (990, BLUE, "Enemy", "StarCraft II built-in AI, difficulty 7 · blue in StarCraft II")]:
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
        for j, (key, col, lab) in enumerate([(r["ours"], RED, "ours"), (r["enemy"], BLUE, "enemy")]):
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
    d.text((60, 1022), "Portraits: real StarCraft II renders of our replays. Stats: StarCraft II unit values (health / shield, "
                       "attack range, speed in game units). Damage hits shields first; shields regenerate, health does not.",
           fill=MUTED, font=font(17))
    im.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "artifacts/final_demo/roles.png")
