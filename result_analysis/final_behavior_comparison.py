"""Comparable behavior diagnostics from final-study TEST-256 game logs.

Reads gzipped step + summary JSONL directly. The four policies use the same test
scenarios and the tools interface. Descriptive comparisons do not identify a
causal effect of messages or planning.
"""
import collections
import glob
import gzip
import json
import math
import re
from pathlib import Path

BASE = Path("result_analysis/logs/final_study/test256")
MODELS = ["awr_sf", "si_beta05", "mappo_si", "si_plan2_base"]
OUT = Path("result_analysis/final_behavior_metrics.json")
SELF = re.compile(r"You are agent a(\d+), a (\w+) at \(([-\d.]+), ([-\d.]+)\), hp (\d+)/(\d+), shield (\d+)/(\d+), weapon cooldown (\d+)")
ENEMY = re.compile(r"^\s+e(\d+) (\w+) at \(([-\d.]+), ([-\d.]+)\), dist ([-\d.]+), hp (\d+)/(\d+), shield (\d+)/(\d+)(\s+\[in range\])?", re.M)
SPREAD = re.compile(r"Team formation:.*?spread ([\d.]+)")
DIRS = {"move_north":(0,1),"move_south":(0,-1),"move_east":(1,0),"move_west":(-1,0)}
EID = re.compile(r"\be(\d+)\b")
CATS = ("attack","move","regroup","retreat","stop","other")
SITS = ("no_enemy","enemy_far","in_range_ready","in_range_cooling","low_hp")

def ratio(c,a,b):
    return c[a]/c[b] if c[b] else None

def metrics(path):
    records = []
    c = collections.Counter()
    prev_tgt = {}
    initial_spread = None
    before_contact = True
    got_together = False
    steps = 0
    for filename in sorted(glob.glob(str(path / "*.jsonl.gz"))):
        with gzip.open(filename,"rt",encoding="utf-8") as f:
            for line in f:
                d=json.loads(line)
                if d.get("summary"):
                    scenario=d.get("scenario")
                    if scenario is None: raise ValueError("missing scenario")
                    c["games"] += 1
                    c["wins"] += bool(d.get("won"))
                    if initial_spread is not None and initial_spread > 4:
                        c["scattered"] += 1
                        c["gathered_before_contact"] += got_together
                    records.append({"scenario":int(scenario),"won":bool(d.get("won")),"counts":dict(c),"plan":d.get("plan_guide")})
                    c=collections.Counter()
                    prev_tgt={}
                    initial_spread=None
                    before_contact=True
                    got_together=False
                    steps=0
                    continue
                recs=d.get("team_a") or []
                if not recs: continue
                steps+=1
                targets=[]
                spreads=[]
                visible=False
                step_first_contact=False
                for rec in recs:
                    prompt=rec.get("prompt") or ""
                    reply=rec.get("reply") or ""
                    try:
                        ans=json.loads(reply)
                        action=str(ans.get("action") or "")
                        msg=str(ans.get("msg") or "")
                    except (ValueError,TypeError):
                        a=re.search(r'"action"\s*:\s*"([^"]+)"',reply)
                        action=a.group(1) if a else ""
                        b=re.search(r'"msg"\s*:\s*"([^"]*)"',reply)
                        msg=b.group(1) if b else ""
                    m=SELF.search(prompt)
                    if not m:
                        c["unparsed_self"]+=1
                        continue
                    c["dec"]+=1
                    agent=int(m[1]); typ=m[2]
                    x,y=float(m[3]),float(m[4])
                    hp=int(m[5])+int(m[7]); maxhp=int(m[6])+int(m[8])
                    cd=int(m[9])
                    c["type_"+typ]+=1
                    c["valid"]+=bool(rec.get("valid",True))
                    if not rec.get("valid",True):
                        c["invalid"]+=1
                    enemies=[]
                    area=prompt.split("Units alive")[0]
                    for e in ENEMY.finditer(area):
                        enemies.append(dict(id="e"+e[1],x=float(e[3]),y=float(e[4]),dist=float(e[5]),
                                            hs=int(e[6])+int(e[8]),inrange=bool(e[10])))
                    inr=[e for e in enemies if e["inrange"]]
                    spread_match=SPREAD.search(prompt)
                    if spread_match:
                        spread=float(spread_match[1])
                        spreads.append(spread)
                        c["spread_parsed"]+=1
                        if spread>4:
                            c["high_spread"]+=1
                            c["regroup_high"]+=action=="regroup"
                    else: c["spread_missing"]+=1
                    if inr: step_first_contact=True
                    if enemies and not inr:
                        c["enemy_far"]+=1
                        nearest=min(enemies,key=lambda e:e["dist"])
                        if action in DIRS:
                            dx,dy=DIRS[action]
                            c["approach_far"] += ((nearest["x"]-x)*dx+(nearest["y"]-y)*dy)>0
                        elif action=="regroup": c["regroup_far"]+=1
                    if inr:
                        c["inrange"]+=1
                        if action.startswith("attack_e"):
                            c["attack_inrange"]+=1
                            chosen=action.split("_")[-1]
                            c["weakest_attack"] += chosen==min(inr,key=lambda e:e["hs"])["id"]
                    if maxhp>0 and hp/maxhp < .35 and enemies:
                        situation="low_hp"
                    elif not enemies: situation="no_enemy"
                    elif not inr: situation="enemy_far"
                    elif cd==0: situation="in_range_ready"
                    else: situation="in_range_cooling"
                    cat=("attack" if action.startswith("attack_e") else
                         "move" if action in DIRS else
                         action if action in ("regroup","retreat","stop") else "other")
                    c["sit_"+situation]+=1
                    c["sit_"+situation+"_"+cat]+=1
                    c["act_"+cat]+=1
                    if action.startswith("attack_e"):
                        c["attacks"]+=1
                        target=action
                        targets.append(target)
                        if agent in prev_tgt and any(e["id"]==prev_tgt[agent][7:] for e in inr):
                            c["switch_eligible"]+=1
                            c["target_switch"]+=target!=prev_tgt[agent]
                        prev_tgt[agent]=target
                    ids=EID.findall(msg.lower())
                    c["message"]+=bool(msg.strip())
                    c["named_msg"]+=bool(ids)
                    if ids:
                        c["saydo"]+=action.startswith("attack_e") and action[8:] in ids
                    c["finish_msg"]+=bool(re.search(r"\b(finish\w*|last hit)\b",msg,re.I))
                    if action=="regroup":
                        c["regroup"]+=1
                if len(targets)>=2:
                    c["multiattack_steps"]+=1
                    c["all_same_target"]+=len(set(targets))==1
                if initial_spread is None and spreads:
                    initial_spread=spreads[0]
                if before_contact and spreads and spreads[0]<=4:
                    got_together=True
                if step_first_contact:
                    before_contact=False
                c["steps"]+=1
    if c: raise ValueError("unterminated game in "+str(path))
    return records

def jsd(p,q):
    mid=[(a+b)/2 for a,b in zip(p,q)]
    def kl(a):return sum(x*math.log2(x/m) for x,m in zip(a,mid) if x>0)
    return (kl(p)+kl(q))/2

def summary(rows):
    c=collections.Counter()
    for r in rows:c.update(r["counts"])
    keys={
      "out_of_range_approach":("approach_far","enemy_far"),
      "target_switch":("target_switch","switch_eligible"),
      "focus_fire":("all_same_target","multiattack_steps"),
      "weakest_in_range":("weakest_attack","attack_inrange"),
      "named_target_messages":("named_msg","dec"),
      "say_do":("saydo","named_msg"),
      "finish_calls":("finish_msg","dec"),
      "regroup_when_spread_gt4":("regroup_high","high_spread"),
      "gather_before_attack_range":("gathered_before_contact","scattered"),
      "invalid_orders":("invalid","dec"),
    }
    rates={k:ratio(c,*pair) for k,pair in keys.items()}
    rates["win_rate"]=ratio(c,"wins","games")
    rates["decisions"]=c["dec"]
    rates["unparsed_self"]=c["unparsed_self"]
    rates["spread_coverage"]=ratio(c,"spread_parsed","dec")
    rates["n_games"]=c["games"]
    rates["scattered_games"]=c["scattered"]
    rates["plans_present"]=sum(bool(r.get("plan")) for r in rows)
    rates["by_type"]={t:round(ratio(c,"type_"+t,"dec") or 0,4) for t in ("zealot","stalker","colossus")}
    rates["situations"]={
      s:{a:ratio(c,"sit_"+s+"_"+a,"sit_"+s) or 0 for a in CATS}
      for s in SITS}
    return rates

def main():
    tables={}
    for name in MODELS:
        rows=metrics(BASE/name)
        scenarios=[r["scenario"] for r in rows]
        if len(rows)!=256 or len(set(scenarios))!=256:
            raise ValueError(f"{name}: expected 256 unique scenarios, got {len(rows)}/{len(set(scenarios))}")
        tables[name]=summary(rows)
        if tables[name]["unparsed_self"] > .05*tables[name]["decisions"]:
            raise ValueError(f"{name}: excessive unparsed prompts")
        print(name, "wins",sum(r["won"] for r in rows),"decisions",tables[name]["decisions"])
    divergences={}
    for first,second in zip(MODELS,MODELS[1:]):
        p,q=tables[first],tables[second]
        divergences[first+"_to_"+second]=sum(
           (sum(p["situations"][s].values())/len(SITS))*jsd(
                [p["situations"][s][a] for a in CATS],
                [q["situations"][s][a] for a in CATS])
           for s in SITS)
    OUT.write_text(json.dumps({"source":"TEST-256 gzipped final-study step logs","models":tables,"situation_action_jsd":divergences},indent=2)+"\n")
    for key in ("out_of_range_approach","target_switch","focus_fire","weakest_in_range","named_target_messages","say_do","finish_calls","regroup_when_spread_gt4","gather_before_attack_range","invalid_orders"):
        print(key,*(f"{name}:{tables[name][key]:.4f}" if tables[name][key] is not None else name+":N/A" for name in MODELS))
if __name__=="__main__":main()
