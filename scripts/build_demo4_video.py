"""Final-video demo viewer: four models on the SAME scenario with identical spawns, real StarCraft II rendering.

Same viewer as artifacts/battle_replay/demo3_video ("Gemma Squad Battle", scripts/battle_template_video.html):
one tab per model, the SC2 video of its replay with unit labels, squad panel and message feed synced to the logs.
Games come from scripts/demo4_play.sh (runs/demo4/<model>/s<start>.jsonl + rep_<start>/ replays).

usage: python scripts/build_demo4_video.py SCENARIO   (after render_demo4.sh has written a-d.mp4 and dumps)
"""
import base64
import glob
import io
import json
import os
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_battle_replay import README  # noqa: E402
from build_demo3 import build_from_replay, caption  # noqa: E402
from build_demo3_video import CAM, FPS, MAP, play_log_as_episode, track  # noqa: E402

OUT = Path("artifacts/final_demo/sc2")
MODELS = [("a", "gemma4b", "Base E4B (untrained)"), ("b", "si_beta05", "Guide-free E4B"),
          ("c", "mappo_si", "Guide-free E4B + MAPPO"), ("d", "si_plan2", "Self-planning E4B")]


def game_files(model, scen):
    """(single-episode play log path, replay path) for a scenario; replays are matched to episodes by order."""
    for log in sorted(glob.glob(f"runs/demo4/{model}/s*.jsonl")):
        start = int(Path(log).stem[1:])
        rows = [json.loads(l) for l in open(log)]
        summ = [r for r in rows if r.get("summary")]
        idx = [i for i, s in enumerate(summ) if s["scenario"] == scen]
        if not idx:
            continue
        k = idx[0]
        reps = sorted(glob.glob(f"runs/demo4/{model}/rep_{start}/*.SC2Replay"), key=os.path.getmtime)
        # split the log into episodes and write the chosen one alone
        eps, cur = [], []
        for r in rows:
            cur.append(r)
            if r.get("summary"):
                eps.append(cur); cur = []
        one = OUT / f"{model}_{scen}.jsonl"
        one.write_text("".join(json.dumps(r) + "\n" for r in eps[k]))
        return one, reps[k], summ[k]
    raise SystemExit(f"{model}: scenario {scen} not found")


def main():
    scen = int(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    games, buf = [], io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, model, name in MODELS:
            log, rep, summ_raw = game_files(model, scen)
            ep = play_log_as_episode(log)
            dump = json.load(open(OUT / f"{k}_units.json"))
            frames, summ, maps = build_from_replay(ep, dump, k, return_maps=True)
            res = "Win" if summ_raw["won"] else "Loss"
            plan = summ_raw.get("plan_guide")
            note = (f"Scenario {scen}: identical units and start positions in all four tabs; tools protocol "
                    "(formation line + regroup/retreat). ")
            if plan:
                note += f"Plan this Self-planning E4B wrote for itself at step 0, shared by all five units: “{plan}” "
            games.append({"label": f"{name} · {res}", "a": f"Gemma 4 E4B · {model}", "b": "Built-in AI (enemy)",
                          "chat": True, "summary": summ, "frames": frames, "final": True, "video": f"{k}.mp4",
                          "fps": FPS, "offset": maps["offset"], "cam": CAM, "track": track(dump, maps),
                          "caption": caption(frames, summ, note + "Video: the real StarCraft II rendering of this game's replay.")})
            z.write(rep, f"tab{len(games)}_{model}_{res}.SC2Replay")
        z.write(MAP, "32x32_flat.SC2Map")
        z.writestr("README.txt", README)
    data = {"title": "Gemma Squads · Learning from a Self-Improving Teacher", "channel": "c2", "games": games,
            "zip": base64.b64encode(buf.getvalue()).decode(), "zip_kb": round(len(buf.getvalue()) / 1024), "n_replays": len(games)}
    html = Path("scripts/battle_template_video.html").read_text().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    (OUT / "index.html").write_text(html)
    print(f"wrote {OUT / 'index.html'} ({len(html) // 1024} KB)")
    for g in games:
        print("  ", g["label"], "|", g["caption"][:160])


if __name__ == "__main__":
    main()
