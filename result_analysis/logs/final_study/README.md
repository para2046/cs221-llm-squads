# Final-study game logs (report_final/main.tex)

These are the raw per-decision logs behind every number in the final report "Learning from Self-Improving Teacher". They are gzipped JSONL. `python -m result_analysis.selfimprove_stats` recomputes the Stage 3–5 numbers from the uncompressed copies in `runs/`. The logs here have the same content.

## Layout

| Directory | What | Report |
|---|---|---|
| `test256/<model>/w0..w7.jsonl.gz` | TEST-256: maps 400000–400255, 8 workers × 32 maps, sampling seed 1000·i+7, tools protocol (`SMAC_SKILLS=1 SMAC_FORMATION=1`), built-in AI at difficulty 7 | Tables stage4, plan; error analysis |
| `old_protocol_128/<model>/` | Maps 400000–400127 without the tools (original protocol) | "Dependence on the interface tools" |
| `teacher31b/<series>/` | Gemma 4 31B teacher games: self-improvement series and baselines | Stage 3, Table blocks, data selection |
| `train_data/selected_games_manifest.jsonl` | The 235 teacher games selected for distillation, with the reason (e.g. block ≥4/5) | Stage 4 data selection |
| `train_data/rewritten_plans.jsonl.gz` | For each selected game: the guide the 31B played with (`guide_orig`) and the plan rewrite used as the Stage 5 target (`guide_before`, `plan_rewritten`) | Stage 5 |

### Models in `test256/`
| Name | Report name | Win rate |
|---|---|---|
| `awr_sf` | Stage-1 AWR with per-unit credit (paired reference) | 140/256 = 54.7% |
| `si_beta05` | Stage-4 student (β = 0.5) | 175 = 68.4% |
| `si_beta05_s1`, `si_beta05_s2` | Same recipe, training seeds 1 and 2 | 60.9%, 60.2% |
| `mappo_si` | Stage-4 student + 2 rounds of MAPPO | 182 = 71.1% |
| `si_lr1e4`, `si_base` | β = 1 with lr 1e-4; β = 1 | 59.4%, 54.7% |
| `last5`, `last5_s1` | Trained on the last 5 games of each series only | 66.0%, 57.4% |
| `si_plan2_base16k`, `si_plan2_base` | Stage 5 self-planning student from the base 4B (16k / all 38.7k examples) | 65.2%, 69.1% |

`teacher31b/`:
- `curve31_raw`: the three 75-game series.
- `evolve31_long_raw` and `series31_more`: 25-game post-game-guide series.
- `evolve31_comms_raw`: the same with communication rules.
- `ingame31_raw`: post-game plus in-game revision.
- `base31_raw` and `guide31_raw`: the 31B without a guide and with the human guide. These are Stage 2 baselines; the human guide is used for evaluation only and never for training.

## Record format
One JSON object per line:
- **Step record**
  - `{episode, step, reward, units: {allies:[{id,type,x,y,hp,hp_max,sh,sh_max}], enemies:[...]}, team_a: [...], team_b: []}`
  - Each `team_a` entry is one unit's decision: `{agent, prompt, reply, action, valid, msg, latency}`.
  - `prompt` is the full observation text the model saw, including team reports, the formation line and the legal actions.
  - `reply` is the raw model output (JSON with `action` and `msg`).
  - Self-improvement games may also carry `guide_mid` (an in-game guide revision).
- **Game summary**
  - `{summary: true, episode, scenario, won, winner, return, steps, dead_allies, dead_enemies, invalid_rate, tokens_a, seconds}`
  - Self-planning students add `plan_guide`: the plan the 4B wrote at step 0.
  - Teacher self-improvement games add `guide_before` and `guide_after`.

Action ids follow SMAC: 0 no-op, 1 stop, 2–5 move N/S/E/W, 6+ attack enemy (id − 6). The tools protocol maps `regroup`/`retreat` onto moves. The action name chosen is in `reply`.

Statistics: compare models **paired by scenario**, with an exact McNemar test on discordant maps. Treat maps, not decisions, as the independent units.
