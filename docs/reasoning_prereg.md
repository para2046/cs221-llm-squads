# Pre-registration: reasoning / commentary experiments

Written Dec 1 2026, ~14:00 PST, **before any of these TEST results were seen**.

## Question

Does training the 4B to write a short analysis before acting improve its play? Does also training it to commentate (with hindsight) improve that further?

## Arms

All arms start from `awr_unit` and are evaluated on TEST-256 (maps 400000–400255), sampling seed 0, paired.

| Arm | Training data | Test output |
|---|---|---|
| `awr_unit` (reference, done) | — | action |
| `awr_goodact` (CONTROL) | the 1,303 "good" moments (31B verdict), **action-only** targets | action |
| `awr_reason` | the same 1,303 moments: `Analysis: <future-free 31B commentary>` + action | analysis + action |
| `awr_reason_mt` | `awr_reason` data + the commentator task (3,000 moments: obs + action + outcome → commentary) in the same LoRA | analysis + action |

## Primary contrasts

Win rate on TEST-256 s0. Exact McNemar test on discordant maps. Holm correction over the 3 contrasts.

| Contrast | What it isolates |
|---|---|
| C1 `awr_reason` vs `awr_goodact` | effect of the **reasoning text**, with the same selected moments |
| C2 `awr_reason_mt` vs `awr_reason` | effect of **adding the commentary task** (confounded with ~3× more training steps; stated) |
| C3 `awr_goodact` vs `awr_unit` | effect of **fine-tuning on selected good moments** |

## Secondary measures (descriptive)

- Analysis present (share of replies with an "Analysis:" line).
- **Consistency:** when the analysis names an enemy eK with an attack intent, is the action attack_eK?
- **Factuality:** HP values and enemy ids in the analysis match the observation.
- Message rate; invalid rate; seconds per game (cost of reasoning).
- `awr_reason` seed 1 (512 games) if it finishes. It is reported, but the primary contrast stays on s0 for all arms.

## Decision rule

- A contrast "shows an effect" only if its Holm-adjusted p < 0.05.
- Otherwise it is reported as "no detectable effect at n = 256": a +11-point gain is about the smallest detectable.

## Known limitations, stated in advance

- One training seed per arm; training-seed variance in this project is as large as the effects.
- Rationales are third-person hindsight commentary with outcome words removed, not first-person foresight plans. A 50-sample audit found no explicit outcome words, but one indirect hint ("preserved the unit's life").
- The commentary verdict largely follows outcomes: a simple outcome rule matches it 82.4% of the time.
- The 31B reasoning tests (prompted analysis, built-in thinking, live commentator) are blocked by the OpenRouter key limit. Partial result: 20/37 vs 20/37.
