# Published results on SMACv2 protoss_5_vs_5 (vs built-in AI), for the report's related-work table
Checked Dec 3 2026. Numbers were read from each paper; ≈ means estimated by eye from SMACv2 Figure 6.
Difficulty 7 is the SMACv2 code default; the papers don't state it.

| Method | Paper | Win | Training |
|---|---|---|---|
| QMIX | Ellis et al., SMACv2, NeurIPS'23 D&B (2212.07489) | ≈71% | 10M steps |
| MAPPO | same | ≈60% | 10M |
| QPLEX | same | ≈55% | 10M |
| IPPO | same | ≈53% | 10M |
| Open-loop MAPPO (no observations) | same | ≈7% | 10M |
| QMIX / HAPPO / MAPPO / HATRPO | Zhong et al., HARL, JMLR'24 (2304.09870), Table 1 | 65.6 / 57.5 / 56.2 / 50.0% | 10M |
| MACA | Zhao & Xie 2025 (2508.06836), Table 2 | 79.0% (MAPPO 56.5%) | 10M |
| MAGIC | Yu et al. 2026 (2605.01805) | 66.5% (QMIX 36.8, MAPPO 47.5) | 10M |
| COMPASS (VLM code skills, GPT-4o-mini) | Li et al., AAMAS'26 (2502.10148) | 57% (prob_obs_enemy=0, harder; MAPPO 32%) | ~300 demo episodes |
| LLM-SMAC ported to SMACv2 | reported by COMPASS | 0% | – |
| SMAC-Talk (Qwen3.5 4B–122B) | Sol & Najjaran 2026 (2606.04202) | terran 5v5 vs Very Easy AI: ≤38%; 4B 3–22% | zero-shot |

Ours (TEST-256, maps 400000–400255): Gemma 4 31B 56.2%; trained 4B (AWR) 56.2%; kite rule bot 60.2%; untrained 4B 23.4%. These come from a few hundred games, not 10M steps.

## Our final-study models on the same task (TEST-256, maps 400000–400255, one pass, T=0.7)
The observation adds a team formation line and regroup/retreat options. awr_unit was re-run under the same settings as the baseline.
- si_beta05 (4B, AWR on the 31B's self-improvement games): 68.4% (seed 0; replicates pending), vs awr_unit 54.7%, p=0.001
- awr_last5: 66.0% (seed 0) / 57.4% (seed 1)
- Old protocol (README table): 31B 56.2%, awr_unit 56.2%, MAPPO 50.8%; rule bots: kite 60.2%, regroup 64.8%; untrained 4B 23.4%
