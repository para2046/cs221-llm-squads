# Discussion: can we borrow the "early / partial-credit reward" of Yang, He-Yueya & Liang (2025),
# "Reinforcement Learning for Machine Learning Engineering Agents" (arXiv 2509.01684)?
Answer from this brief alone (you cannot read the repo). English, <= 1200 words. Be concrete and critical.

## The paper (summary)
- Qwen2.5-3B agent writes an ML solution script in one generation; reward = test score. PPO (GAE, clip 0.2, kl 0.001,
  batch 128, lr 1e-5, 8xA100, 1-3 days per task, 12 MLEBench tasks). RL'd 3B beats prompted Claude-3.5/GPT-4o by ~22%.
- Problem 1, variable action duration: async distributed RL over-samples fast actions -> converges to fast but weak
  solutions (logistic regression). Fix: weight each action's gradient by its execution time dt_k (rescaled by batch mean).
- Problem 2, sparse reward: a script failing at data loading gets the same reward as a nearly-correct one. Fix
  ("environment instrumentation" = partial credit): a FROZEN copy of the base model inserts print statements for 7 fixed
  milestones (imported packages, loaded data, defined model, training loss, trained model, testing loss, predicted test
  labels); each milestone printed = +0.1; total failure = -10; valid run = grader score (about -1..1). Using a separate
  frozen LM to instrument is their anti-reward-hacking measure. Ablation: faster/steadier learning, fewer runs that never
  find a valid solution. Also: half the prompts ask the agent to improve its PREVIOUS solution with its logged scores
  (+8% on 10/12 tasks).

## Our project
- SMACv2 10gen_protoss 5v5 vs built-in AI (difficulty 7). Each of 5 units is a separate call to Gemma 4 E4B (LoRA):
  text observation + 5-step own history -> JSON {"action": legal action, "msg": <=8 words}. ~60 steps per game,
  ~280 decisions per game. Teacher Gemma 4 31B (prompted) ~70%.
- Training reward ("shaped2", training only): team potential Phi = 0.5*(ally hp frac - enemy hp frac) + 0.25*(alive
  diff)/n, r_t = Phi(s_t+1) - Phi(s_t), plus +-2 at the end. MAPPO also has a per-unit zero-sum "own" credit term.
- Online RL (MAPPO / GRPO / expert iteration, 16-64 games per update, ~100 updates total) did NOT improve: everything
  sits at ~50% on 128 dev maps; MAPPO vs SFT paired 64 vs 60 wins (p=0.68). Large lr drifts/collapses. Evaluation noise:
  same checkpoint 57.8% vs 43.8% on the same 64 maps with two sampling seeds.
- Offline AWR on 208 teacher games (44k decisions), dev-128 paired, same maps/seed:
    old recipe (baseline = mean return-to-go at the same step index, team return)   53.1% (68/128)
    + state-dependent linear baseline (R^2 0.39 vs 0.01)                             50.8% (65/128)
    + per-unit damage credit: enemy hp+shield lost between steps split among the units that ordered attack_e<k>,
      added to that unit's return-to-go (coef 3)                                     58.6% (75/128), vs SFT 60/128 p=0.036
  A coef-6 variant and a 2-epoch variant are training. Teacher is being re-scored on 256 fresh maps for a paired test.
- Constraints: never put our tactical analysis in prompts; shaped reward only for training; select on dev, test once.

## Questions
1. Which ideas transfer? Map each paper idea (partial credit, frozen instrumenter, duration-aware gradient,
   improve-previous-solution prompts) to our setting, or say why not.
2. "Early reward" in our game: what milestone/partial-credit signals are measurable from game state (not from the
   model's text, so not hackable), and which of them encode OUR tactical opinions (we must avoid that) vs neutral
   progress? Is per-unit damage credit already this idea? What else (e.g. survival credit, being targeted/tanking,
   first-contact, kills) and how to weight vs the final outcome?
3. Duration analogue: our decisions have equal env duration, but games have different lengths and units die at
   different times (dead units stop producing samples). Is there a frequency bias in our data (long games / surviving
   units over-represented), and should we reweight per episode or per unit?
4. Given that online RL with ~16-64 games/update failed but offline AWR with better credit helped, what is the best
   next experiment for 5 days on 3 L40S: (a) AWR with richer per-unit credit, (b) the same credit inside online MAPPO,
   (c) improve-previous-game prompts (self-improvement / memory), (d) something else? Rank with expected gain and risk.
5. What could make the 58.6% result spurious, and how would you check it cheaply?
