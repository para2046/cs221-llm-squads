# Discussion brief: 10-day research plan (Nov 20-30 2026), CS221 project "small LLM squad in SMACv2"

You are a research collaborator. Repo: ~/cs221/project (read README.md, docs/*.md, smac_llm/*.py, report/main.tex,
result_analysis/README.md). Do NOT open or print .env or any key/token files (data/env_token). Read-only: do not edit
files, do not launch jobs. Another agent (Claude) is running RL on the cluster and will merge your opinions with its own.

## Facts
- Env: SMACv2 10gen_protoss 5v5 vs built-in AI difficulty 7. Each unit is a separate call to Gemma 4 E4B (LoRA);
  text observation -> JSON reply {"action": "<legal action>", "msg": "<=8 words"}; 5-step own history (game facts only).
- Test maps (seeds 200000-63, used once): Gemma 4 31B teacher 70.3%, GPT-5.6 Luna 64.1%, E4B SFT+MAPPO(23 rounds) 60.9%,
  E4B SFT 53.1%, Gemini 3.5 Flash-Lite 53.1%, untrained E4B 21.9%. GRPO vs AI (23 rounds) 45.3%.
  Dev maps 100000+ for checkpoint selection. Closed-model logs: runs/evalonly_luna_*, runs/evalonly_gflashlite_*;
  31B logs result_analysis/logs/new_31b; analysis scripts scripts/behavior_*.py, action_msg_shift.py, gain_analysis.py.
- RL: MAPPO (centralized critic on 130-dim global state, token-level PPO clip, KL to SFT adapter), GRPO (group 4),
  expert iteration arm (keep won games, BC). 16 games/round, ~75 min per round on one L40S; 2-4 GPUs; clip fraction <1%.
  A campaign continues MAPPO/GRPO from round 23 until Nov 26 (scripts/campaign_*.sh).
- Constraints: no DeepSeek models (citing the GRPO paper ok); closed models evaluation only (no distillation from them);
  never inject our tactical analysis into prompts; shaped reward only for training; select on dev, test once.

## Questions from the user (answer each concretely, with what to run, cost in GPU-hours, and risk)
0. RL algorithm design: anything better than what we have? DAPO (clip-higher, dynamic sampling, token-level loss,
   overlong), offline RL (AWR/IQL/ILQL, filtered BC / ReST / expert iteration), turn-level credit, larger batches,
   population/self-play. Which is most likely to push E4B past the 31B teacher (70.3%) within ~10 days of 2-4 L40S?
1. The action is effectively a tool call (pick one legal action from a menu, as JSON). Are we training tool-calling
   ability? Is the design "agentic" enough? What would a more agentic version look like (e.g. actions as function
   calls with arguments, query tools like get_unit_info / look_up_enemy, multi-step reasoning before acting, a
   team-planner tool) and is that worth it given compute?
2. Long-context engineering: let the model read logs of its own previous games (see docs/memory_design.md). Design it:
   what to store, how to compress, cross-game vs same-seed retry, and how to keep it compatible with RL training
   (does the policy train with memory in context?). Note: lessons must be written by the model itself, not us.
3. Why do closed models (Luna 64.1%, Gemini Flash-Lite 53.1%) lose to Gemma 31B? Propose an action-pattern analysis
   like the report's (attack share, focus fire, retreats, message use, invalid rate, per-unit-type behaviour,
   when they lose). Look at the logs and give preliminary numbers if you can compute them cheaply (python only, read-only).
4. Collusion / secret incentives: design an experiment (e.g. one unit gets a private reward for survival or for
   kills; measure free-riding, deception in messages, effect on team win rate; with and without RL).
5. Agent evaluation: course CS329Z homework 1 harness is at ~/cs329z/assignment1-harness (simulation/: personas,
   rule checks + LLM judge, run records). Homework 2 is not on the cluster. How should we evaluate our agents beyond
   win rate (rule-based checks on trajectories, LLM judge of messages/plans, robustness tests, cost)?

Finish with: a ranked 10-day plan (day by day), and the 2-3 things you disagree with in the current setup.
Write your answer in English, max ~1500 words.
