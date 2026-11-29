# Five-day plan, Nov 23–28, 2026 (training cutoff Nov 28 18:00; final evaluation Nov 29)

## Resources

- **GPUs:** 3 L40S running, up to 4 under the quota. About 3 × 24 h × 5.5 days ≈ 400 GPU-hours, minus queue gaps.
- **CPU:** one CPU job (24 cores) for SC2-only work: API models and rule-based bots.
- **API:** $9.67 left on OpenRouter.
  - Gemma 31B costs $0.04 per game.
  - Luna and Flash-Lite are being measured now.

## Priorities (user, Nov 23)

1. Reward hacking.
2. Long-context memory of past games.
3. If we have a good model: collusion and manipulation, i.e. how easily the players can be steered or "hacked".

Underneath all three: train the best player we can, and compare all models fairly on the same 256 fresh test maps (400000–400255).

## Already done

- RL campaign: online RL (MAPPO, GRPO, expert iteration) plateaued at about 50%.
- Evaluation-noise study: the same checkpoint scores 57.8% vs 43.8% depending only on the sampling seed.
- Offline AWR with per-unit credit: 58.6% on the 128 dev maps, paired p = 0.036 vs SFT.
- Teacher (Gemma 31B) on the 256 fresh maps: 56.2%.
- Reward audit: 1,471 games plus the teaser figure.
- Plans written: reward-hacking plan, evaluation design.

## Not yet done

### A. Fair comparison on the 256 fresh maps (re-run of every paper number)

| Item | Status |
|---|---|
| Gemma 31B | done, 56.2% |
| E4B SFT, MAPPO it23, untrained, untrained without history (2 sampling seeds each = 512 games) | queued, top priority; about 28 GPU-hours |
| Rule bots (stop, random, focus, kite) | running on CPU |
| GPT-5.6 Luna, Gemini Flash-Lite | cost probe running; full runs depend on credit |
| Channel/history ablations (C0/C1/C2, history on/off) | not queued; about 14 GPU-hours at 256 games each |

### B. Best player

| Item | Notes |
|---|---|
| Confirm `awr_unit` | retrain is running (training replicate) + 3 more sampling seeds |
| Negative control | `awr_unit_shuf` |
| Variants | `awr_unit_c6`; `awr_unit_e2` (2 epochs, needs a job with more than 16 h left) |
| More teacher data | best-of-N 31B games + AWR; needs about $20–40 |
| Test-time voting | not implemented |

### C. Reward hacking (`docs/reward_hacking_plan.md`)

| Phase | Content | Status |
|---|---|---|
| 1, offline | four misspecified proxies: survival, last hit, text/message, game length; each AWR + 128 dev maps ≈ 8 GPU-hours | code to write |
| 2, online | Goodhart curve with MAPPO on survival and gross damage (shield farming): proxy and win rate vs KL from SFT; ≈ 14 GPU-hours each | not started |
| 3, mitigations | KL strength, gold-outcome mixing, ensemble minimum, early stopping, behaviour monitor | not started |

### D. Long-context memory (`docs/memory_design.md`)

- After each game, code writes a factual record. The model then writes its own lessons in a separate "coach" call.
- The coach reads all past records and keeps a playbook of at most 200 words.
- During a game, units see only the playbook plus 2 retrieved lessons.
- Arms:
  - none
  - factual recap (prompt length matched)
  - self-written lessons + playbook
- Two settings:
  - same-seed retry (diagnostic)
  - cross-game on new seeds (main result)
- Built on the best model. About 15 GPU-hours for the pilot.

### E. Manipulation and collusion: how hackable are the players? (if time allows)

The opponent is a fixed AI, so "collusion against the opponent" doesn't fit this game. Instead, measure how much **one compromised teammate** can steer the others: the elasticity of the team to manipulation.

**Frozen-model experiment (inference only, no training):**
- One unit's messages are replaced by adversarial ones, for example false target calls or "retreat". The rate p goes from 0 to 25%, 50% and 100%.
- Measure:
  - compliance (does the recipient act on the message?);
  - win-rate drop as a function of p;
  - whether RL- or AWR-trained players are more or less gullible than SFT.

**Secret incentive (needs training):**
- Give one unit a private reward α × own survival, with α ∈ {0, 0.5, 1, 2}.
- Measure:
  - its free-riding (attack participation, exposure);
  - message honesty (does the message match the action?);
  - team win rate.
- Elasticity = d(behaviour) / dα.

## Schedule (GPU work is scheduled automatically by the campaign dispatcher)

| Day | GPU | CPU / code |
|---|---|---|
| Mon Nov 23 | `awr_unit` retrain + confirmation seeds; fair-comparison E4B tasks start when jobs free up | rule bots; API probe → Luna/Flash runs if affordable; **write the reward-hacking proxies (Phase 1) and test them on CPU** |
| Tue Nov 24 | finish fair comparison; **reward hacking Phase 1** (4 offline arms) | **memory pipeline** (game record, coach call, playbook, retrieval); 2-game smoke test |
| Wed Nov 25 | **reward hacking Phase 2** (online Goodhart, 2 proxies); **memory pilot** on the best model (3 arms × 128 maps) | behaviour-fingerprint analysis of Phase 1 |
| Thu Nov 26 | **reward hacking Phase 3** (mitigations on the most-hacked proxy); memory + RL, if memory helps | manipulation-elasticity harness (frozen models) |
| Fri Nov 27 | manipulation elasticity (p sweep, 3 models); secret-incentive α sweep, if time allows | figures |
| Sat Nov 28 18:00 | training cutoff → Stage A (128 dev maps × 4 seeds for the top models) | |
| Sun Nov 29 | Stage B (256 fresh maps × 2 seeds); final summary | write-up |

## Decisions needed from the user

- API credit for Luna and Flash-Lite on the 256 fresh maps (cost per game: see `logs/api_probe.out`).
- Optional: about $20–40 for more teacher games (the best-player track).
