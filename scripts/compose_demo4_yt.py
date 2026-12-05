"""1920x1080 demo video: the four real-SC2 renders (artifacts/final_demo/sc2/{a,b,c,d}.mp4) in one row.

Each game: a camera that follows the fight (crop of the 1080x1080 fixed-camera render around all living units),
shield/hp bars and a0..a4 / e0..e4 tags drawn from the replay unit dump, and a live feed under it with every unit's
order and team message at the current step. The Self-planning E4B's step-0 plan runs in a compact strip along the bottom.

Frames are one game loop each (render_replay_sync.py --step-mul 1); one SMAC step = 8 game loops.
usage: python scripts/compose_demo4_yt.py SCENARIO [OUT.mp4]
"""
import json
import math
import re
import sys

import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

D = "artifacts/final_demo/sc2"
TILES = [("a", "gemma4b", "Base E4B (untrained)"), ("b", "si_beta05", "Guide-free E4B"),
         ("c", "mappo_si", "Guide-free E4B + MAPPO"), ("d", "si_plan2", "Self-planning E4B")]
CAM = [1367.7596054980163, 31.65560701823288, 1.1954687408925466, 538.7697930882259, 1153.2569541875919, -2.907612198239324]
HEIGHT = {"zealot": 1.0, "stalker": 1.3, "colossus": 3.6}
W, H, FPS, LPS = 1920, 1080, 16, 8
G, HEAD, BAR, TW, TH, LH = 10, 50, 30, 467, 752, 19     # gap, header, label bar, tile video w/h, feed line height
FEED = 5 * LH + 8
SRC = 1080
TOPY = 200  # render row of the far (top) map edge, proj(16, 30)
GROUND, PANEL, INK, SOFT, MUTED = (11, 16, 24), (18, 26, 38), (223, 231, 241), (195, 207, 222), (135, 150, 171)
TEAL, ORANGE, GOOD, BAD, PLAN, ATK, MV = (67, 209, 200), (242, 162, 58), (111, 220, 140), (255, 107, 94), (127, 178, 255), (255, 138, 120), (160, 176, 196)
SHIELD, HP, MID = (79, 195, 255), (111, 220, 140), (233, 211, 106)


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for d in ["/usr/share/fonts/dejavu/", "/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu-sans-fonts/"]:
        try:
            return ImageFont.truetype(d + name, size)
        except OSError:
            pass
    return ImageFont.load_default()


FB, FS, FSB, FBIG, FT, FP, FPB, FTAG = (font(17, True), font(14), font(14, True), font(44, True), font(28, True),
                                       font(16), font(16, True), font(12, True))


def proj(X, Y):
    f, Dd, phi, ox, oy, ty = CAM
    dX, dY = X - 16, Y - ty
    z = Dd + dY * math.cos(phi)
    return ox + f * dX / z, oy - f * dY * math.sin(phi) / z, f / z


def load(model, scen):
    rows = [json.loads(l) for l in open(f"{D}/{model}_{scen}.jsonl")]
    summ = [r for r in rows if r.get("summary")][0]
    steps, first = [], None
    for r in rows:
        if "team_a" not in r:
            continue
        first = first or r["units"]
        types = {u["id"]: u["type"] for u in r["units"]["allies"]}
        alive = {u["id"]: u["hp"] > 0 for u in r["units"]["allies"]}
        lines = {}
        for d in r["team_a"]:
            m = re.search(r'"action":\s*"(\w+)', d.get("reply", ""))
            lines[int(d["agent"])] = (m.group(1) if m else "invalid", d.get("msg") or "")
        steps.append([(i, types.get(i, "?"), alive.get(i, False), *lines.get(i, ("", ""))) for i in range(5)])
    return steps, summ, first


def tag_ids(dump, first):
    """replay unit tag -> ('a'|'e', id, type) by matching start positions with the play log's step 0."""
    f0 = next(f for f in dump["units"] if f)
    out = {}
    for side, owner, key in (("a", 1, "allies"), ("e", 2, "enemies")):
        for u in [u for u in f0 if u["owner"] == owner]:
            best = min(first[key], key=lambda v: (v["x"] - u["x"]) ** 2 + (v["y"] - u["y"]) ** 2)
            out[u["tag"]] = (side, best["id"], best["type"])
    return out


def camera(dump, n):
    """Per-frame crop box (x0, y0, w, h) in 1080 render pixels following every living unit, smoothed."""
    asp = TH / TW
    raw = []
    for i in range(n):
        us = [u for u in dump["units"][min(i, len(dump["units"]) - 1)] if u["hp"] > 0]
        if not us:
            raw.append(raw[-1] if raw else (540, 540, 1080)); continue
        p = [proj(u["x"], u["y"]) for u in us]
        x0, x1 = min(q[0] for q in p) - 80, max(q[0] for q in p) + 80
        y0, y1 = min(q[1] for q in p) - 120, max(q[1] for q in p) + 60
        w = max(x1 - x0, (y1 - y0) / asp, 380)
        raw.append(((x0 + x1) / 2, (y0 + y1) / 2, w))
    a = np.array(raw, float)
    k = 41
    pad = np.pad(a, ((k // 2, k // 2), (0, 0)), mode="edge")
    sm = np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(3)], 1)
    out = []
    for cx, cy, w in sm:
        w = min(w, SRC); h = w * asp
        if h > SRC - TOPY:                      # never show the black sky above the far map edge
            h = SRC - TOPY; w = h / asp
        cx = min(max(cx, w / 2), SRC - w / 2); cy = min(max(cy, TOPY + h / 2), SRC - h / 2)
        out.append((cx - w / 2, cy - h / 2, w, h))
    return out


def tile_frame(frame, box, units, ids):
    x0, y0, w, h = box
    im = Image.fromarray(frame[..., :3]).crop((round(x0), round(y0), round(x0 + w), round(y0 + h))).resize((TW, TH), Image.LANCZOS)
    s = TW / w
    d = ImageDraw.Draw(im, "RGBA")
    for u in units:
        if u["hp"] <= 0 or u["tag"] not in ids:
            continue
        side, i, typ = ids[u["tag"]]
        px, py, k = proj(u["x"], u["y"])
        ly = py - HEIGHT.get(typ, 1.3) * k * 0.95 - 6
        x, y = (px - x0) * s, (ly - y0) * s
        col = TEAL if side == "a" else ORANGE
        bw = 40
        d.rectangle((x - bw / 2 - 2, y - 1, x + bw / 2 + 2, y + 10), fill=(5, 8, 12, 220), outline=col + (255,))
        if u.get("sh_max"):
            d.rectangle((x - bw / 2, y + 1, x - bw / 2 + bw * u["sh"] / u["sh_max"], y + 3), fill=SHIELD)
        fr = u["hp"] / (u.get("hp_max") or 1)
        d.rectangle((x - bw / 2, y + 5, x - bw / 2 + bw * fr, y + 8), fill=HP if fr > .5 else MID if fr > .25 else BAD)
        t = f"{side}{i}"
        tw = d.textlength(t, font=FTAG)
        d.rounded_rectangle((x - tw / 2 - 4, y - 18, x + tw / 2 + 4, y - 3), 3, fill=(7, 11, 17, 200))
        d.text((x - tw / 2, y - 18), t, fill=col, font=FTAG)
    return im


def fit(d, text, f, width):
    if d.textlength(text, font=f) <= width:
        return text
    while text and d.textlength(text + "…", font=f) > width:
        text = text[:-1]
    return text + "…"


def bar(label, won):
    im = Image.new("RGB", (TW, BAR), GROUND); d = ImageDraw.Draw(im)
    d.text((8, 5), label, fill=TEAL, font=FB)
    r, c = ("WIN", GOOD) if won else ("LOSS", BAD)
    w = d.textlength(r, font=FSB)
    d.rounded_rectangle((TW - w - 22, 4, TW - 4, BAR - 4), 5, outline=c, width=2)
    d.text((TW - w - 13, 6), r, fill=c, font=FSB)
    return np.asarray(im)


def feed(step_lines, ended):
    im = Image.new("RGB", (TW, FEED), PANEL); d = ImageDraw.Draw(im)
    for k, (i, typ, alive, act, msg) in enumerate(step_lines):
        y = 4 + k * LH
        d.text((8, y), f"a{i} {typ[:7].capitalize()}", fill=SOFT if alive else MUTED, font=FSB)
        if not alive:
            d.text((110, y), "dead", fill=MUTED, font=FS); continue
        if ended:
            continue
        col = ATK if act.startswith("attack") else TEAL if act in ("regroup", "retreat") else MV
        d.text((110, y), act.replace("_", " "), fill=col, font=FS)
        if msg:
            d.text((206, y), fit(d, f"“{msg}”", FS, TW - 212), fill=INK, font=FS)
    return np.asarray(im)


def banner(im, won):
    d = ImageDraw.Draw(im, "RGBA")
    r, c = ("WIN", GOOD) if won else ("LOSS", BAD)
    w = d.textlength(r, font=FBIG); x0, y0 = (TW - w) / 2 - 24, TH / 2 - 38
    d.rounded_rectangle((x0, y0, x0 + w + 48, y0 + 76), 10, fill=(7, 11, 17, 205), outline=c + (255,), width=3)
    d.text((x0 + 24, y0 + 12), r, fill=c, font=FBIG)
    return im


def chrome(scen, plan):
    im = Image.new("RGB", (W, H), GROUND); d = ImageDraw.Draw(im)
    d.text((G + 2, 10), "Gemma Squads", fill=TEAL, font=FT)
    x = G + 2 + d.textlength("Gemma Squads", font=FT) + 22
    d.text((x, 19), f"Same StarCraft II map ({scen}), identical spawns · four versions of one 4B model, one agent per unit, "
                    "vs the built-in AI (difficulty 7) · tags: a = ours, e = enemy; bars: shield / health", fill=SOFT, font=FP)
    y0 = HEAD + BAR + TH + FEED + 2 * G
    d.rounded_rectangle((G, y0, W - G, H - G), 10, outline=PLAN, width=2, fill=(10, 15, 23))
    d.text((G + 16, y0 + 8), "Self-planning E4B · plan written at step 0, shared by all five units:", fill=PLAN, font=FPB)
    items = [s.strip() for s in re.split(r"(?:^|\s)\d\.\s+", plan) if s.strip()]
    colw = (W - 2 * G - 48) // 2
    for k, s in enumerate(items):
        cx = G + 16 + (k // 3) * (colw + 16); cy = y0 + 32 + (k % 3) * 22
        d.text((cx, cy), f"{k + 1}.", fill=PLAN, font=FPB)
        d.text((cx + 24, cy), fit(d, s, FP, colw - 28), fill=(207, 224, 255), font=FP)
    return np.asarray(im)


def main():
    scen = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else f"artifacts/final_demo/demo4_{scen}_youtube.mp4"
    tiles, plan = [], ""
    for k, model, name in TILES:
        steps, summ, first = load(model, scen)
        dump = json.load(open(f"{D}/{k}_units.json"))
        fr = iio.mimread(f"{D}/{k}.mp4", memtest=False)
        tiles.append(dict(fr=fr, steps=steps, bar=bar(name, summ["won"]), won=summ["won"], dump=dump,
                          ids=tag_ids(dump, first), cam=camera(dump, len(fr))))
        plan = summ.get("plan_guide") or plan
    base = chrome(scen, plan)
    n = max(len(t["fr"]) for t in tiles) + 3 * FPS
    wr = iio.get_writer(out, fps=FPS, codec="libx264", quality=8, macro_block_size=8, pixelformat="yuv420p")
    cache = {}
    for i in range(n):
        cv = base.copy()
        for j, t in enumerate(tiles):
            x, y = G + j * (TW + G), HEAD
            m = len(t["fr"]); ended = i >= m; fi = min(i, m - 1)
            if ended and (j, "end") in cache:
                img = cache[(j, "end")]
            else:
                img = tile_frame(t["fr"][fi], t["cam"][fi], t["dump"]["units"][min(fi, len(t["dump"]["units"]) - 1)], t["ids"])
                if ended:
                    img = banner(img, t["won"]); cache[(j, "end")] = img
            s = min(i // LPS, len(t["steps"]) - 1)
            if (j, s, ended) not in cache:
                cache[(j, s, ended)] = feed(t["steps"][s], ended)
            cv[y:y + BAR, x:x + TW] = t["bar"]
            cv[y + BAR:y + BAR + TH, x:x + TW] = np.asarray(img)
            cv[y + BAR + TH:y + BAR + TH + FEED, x:x + TW] = cache[(j, s, ended)]
        wr.append_data(cv)
    wr.close()
    print("wrote", out, n, "frames")


if __name__ == "__main__":
    main()
