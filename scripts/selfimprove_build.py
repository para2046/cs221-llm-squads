"""Dec 3 (user): self-improvement training set = the Gemma-4-31B's OWN games under its OWN self-written, self-revised
strategy guide (no human/bot tactics), DEV maps only (570000+/580000+/590000+; never TEST 400000+).
Rules (user): 25-game (and 20-game) series -> every non-overlapping 5-game block before the last 5 with >= 4/5 wins (> 70%),
plus the last 5 games. 75-game series -> every 5-game block with >= 4/5 wins. Writes one play-log file per game plus
manifest.jsonl (source, series, episode, scenario, won, reason)."""
import json, glob, os, collections, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "runs/selfimprove_train"
os.makedirs(OUT, exist_ok=True)
SRC = {"evolve31_long_raw": "post-game guide, 25-game series", "evolve31_comms_raw": "post-game guide + comm rules, 25",
       "ingame31_raw": "post-game + in-game guide, 20", "series31_more": "post-game guide, 25 (new)",
       "curve31_raw": "post-game guide, 75-game series"}
man = open(f"{OUT}/manifest.jsonl", "w"); cnt = collections.Counter(); won = collections.Counter()
for src in SRC:
    for f in sorted(glob.glob(f"runs/{src}/*.jsonl")):
        E = collections.defaultdict(list); S = {}
        for l in open(f):
            x = json.loads(l)
            (S.__setitem__(x["episode"], x) if x.get("summary") else E[x["episode"]].append(x))
        N = {"curve31_raw": 75, "ingame31_raw": 20}.get(src, 25)
        if len(S) < N: continue                                   # incomplete series
        keep = {}
        last = range(N - 5, N) if N != 75 else range(0)
        for b in range(0, N - (5 if N != 75 else 0), 5):
            if sum(S[k]["won"] for k in range(b, b + 5)) >= 4:
                for k in range(b, b + 5): keep[k] = f"block g{b+1}-{b+5} >=4/5"
        for k in last: keep[k] = "last 5 games"
        for k, why in sorted(keep.items()):
            assert S[k]["scenario"] >= 570000
            name = f"{src}_{os.path.basename(f)[:-6]}_e{k}.jsonl"
            with open(f"{OUT}/{name}", "w") as g:
                for z in sorted(E[k], key=lambda z: z["step"]): g.write(json.dumps(z) + "\n")
                g.write(json.dumps(S[k]) + "\n")
            man.write(json.dumps({"file": name, "source": src, "series": os.path.basename(f)[:-6], "episode": k,
                                  "scenario": S[k]["scenario"], "won": S[k]["won"], "reason": why}) + "\n")
            cnt[(src, why.split()[0])] += 1; won[(src, why.split()[0])] += S[k]["won"]
tot = sum(cnt.values()); tw = sum(won.values())
for k in sorted(cnt): print(f"{k[0]:20s} {k[1]:6s} {cnt[k]:4d} games, {won[k]} won")
print(f"TOTAL {tot} games, {tw} won ({tw/max(1,tot):.0%})")
