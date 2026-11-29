# 10-day plan, Nov 20–30 2026 / 十天计划

**Goal / 目标：** find out whether an RL method can make the Gemma 4 E4B squad beat the other agents: the 31B teacher (70.3%), GPT-5.6 Luna (64.1%) and Gemini 3.5 Flash-Lite (53.1%).
看 RL 训练方法能不能让 Gemma 4 E4B 小队超过其他 agent：31B 教师（70.3%）、GPT-5.6 Luna（64.1%）、Gemini 3.5 Flash-Lite（53.1%）。

**Inputs / 依据：** this plan merges Claude's view with a Codex review. Codex's reply is in `docs/discuss/codex_reply.md`. Its sandbox could not start, so it answered from the brief alone (`docs/discuss/brief_for_codex.md`) and did not read the repo.
本计划综合了 Claude 的意见和一次 Codex 评审（`docs/discuss/codex_reply.md`）。Codex 的沙箱没能启动，所以它只根据简报（`docs/discuss/brief_for_codex.md`）回答，没有读代码。

**Compute / 算力：** 2 L40S GPUs now (up to 4 under the QOS cap). One RL round is about 75 min (1.25 GPU-hours). Ten days on 2–4 GPUs is roughly 480–960 GPU-hours, minus queue time.
现在 2 块 L40S（QOS 上限 4 块）。一轮 RL 约 75 分钟（1.25 GPU 小时）。2–4 块 GPU 跑 10 天约 480–960 GPU 小时，还要扣掉排队时间。

## Rule changes we agree on / 我们一致同意的规则调整

- **Fresh final test set / 换一套新的最终测试图：** we have looked at seeds 200000+ several times while writing the report. The final claim will use new seeds 400000–400063, run once, and the teacher 31B plays the same seeds via OpenRouter (cheap). Checkpoints are still chosen on the dev seeds 100000+.
  写报告时 200000+ 已经看过好几次了。最终结论改用新种子 400000–400063，只跑一次，教师 31B 也通过 OpenRouter 在同样的种子上跑（便宜）。检查点仍在开发种子 100000+ 上选。
- **Paired comparison with intervals / 配对比较并给出区间：** a "student beats teacher" claim needs a paired comparison on the same maps (win/loss per map) with a confidence interval, not just two percentages.
  要说"学生超过老师"，需要在同一批图上做配对比较（逐图的胜负），并给出置信区间，而不是只比两个百分比。

## 0. RL algorithm design / RL 算法设计

Current state: MAPPO (centralized critic, KL to SFT) is the best so far at 60.9%. GRPO vs the AI did worse (45.3%).
现状：MAPPO（集中式 critic，加对 SFT 的 KL 约束）目前最好，60.9%；GRPO 对 AI 更差（45.3%）。

| Priority | Change | Why | Cost |
|---|---|---|---|
| 1 | **Action-weighted loss** (`--action-weight`, arm `mappo_v3`, w = 0.75) | Measured on MAPPO replies (Nov 21): each decision already has equal weight, and action tokens are 54% of a reply. But only 6% of action tokens are uncertain (p < 0.9), versus 11% of message tokens, so messages get about 60% of the effective gradient. | Same start as v2 (`mappo_full` it23); one change |
| 2 | **Larger batch**: 32 games per update instead of 16 | 16 games is a noisy basis for each update | Same total games, half as many updates |
| 3 | **GRPO with DAPO dynamic sampling**: drop groups whose 4 games all have the same outcome, and log how many are dropped | Groups that are all-win or all-loss have zero advantage and only add noise | Small code change |
| 4 | **Offline**: (a) expert iteration (already running as `ei_v1`); (b) AWR on all our existing MAPPO/GRPO rollouts (thousands of games, including the losses) | Cheap, and reuses data we already have | 8–20 GPU-h |
| — | **Not doing**: DAPO clip-higher (<1% of tokens hit the clip); IQL/ILQL and population self-play (too much new code; the target is the fixed built-in AI) | | |

| 优先级 | 改动 | 原因 | 成本 |
|---|---|---|---|
| 1 | **动作加权损失**（`--action-weight`，方向 `mappo_v3`，w = 0.75） | 11/21 在 MAPPO 回复上实测：每次决策本来就是等权的，动作 token 占回复的 54%。但动作 token 里只有 6% 不确定（p < 0.9），消息 token 有 11%，所以消息拿到了约 60% 的有效梯度。 | 和 v2 同一起点（`mappo_full` 第 23 轮）；只改这一处 |
| 2 | **更大批量**：每次更新用 32 局而不是 16 局 | 每次更新只用 16 局，噪声太大 | 总局数不变，更新次数减半 |
| 3 | **GRPO 加 DAPO 动态采样**：丢掉 4 局结果全相同的组，并记录丢了多少 | 全赢或全输的组优势为零，只增加噪声 | 小改动 |
| 4 | **离线**：(a) 专家迭代（已作为 `ei_v1` 在跑）；(b) 在我们已有的全部 MAPPO/GRPO rollout 上做 AWR（几千局，包括输的） | 便宜，而且复用现有数据 | 8–20 GPU 小时 |
| — | **不做**：DAPO 的 clip-higher（只有不到 1% 的 token 碰到裁剪）；IQL/ILQL 和种群自我对弈（新代码太多，而对手是固定的内置 AI） | | |

## 1. Is it a tool call, and is it agentic enough? / 动作算不算 tool call，够不够 agentic？

**Yes, and it is narrow.** Each step is one tool call: pick one function from a menu of legal actions and return it as JSON, plus a message. RL is therefore training state-conditioned tool selection, plus a little communication.
**算，但很窄。** 每一步都是一次 tool call：从合法动作菜单里选一个函数，用 JSON 返回，再附一条消息。所以 RL 训练的是"按状态选工具"，外加一点沟通。

What it does not test / 它不考察的：
- deciding what information to fetch / 决定去查什么信息
- multi-step calls before acting / 行动前的多步调用
- using memory / 使用记忆

A more agentic version, in increasing cost / 更 agentic 的版本，按成本从低到高：
1. **Typed actions / 带类型的动作：** `attack(target_id)`, `move(direction)`. This is an interface change only.
   只是改接口。
2. **One optional query before acting / 行动前可选一次查询：** for example `get_unit_info(id)` or `team_status()`, returning only facts the unit can already observe. Compare this against putting the same facts straight into the prompt. Measure win rate, validity and latency. Pilot: 32 paired dev games, 5–10 GPU-h.
   返回的只是单位本来就能看到的事实。和"把同样的事实直接放进提示"对比。测胜率、合法率和延迟。试点：32 局配对开发图，5–10 GPU 小时。
3. **A memory tool `read_past_games(query)` / 记忆工具：** this is item 2 below, and the most agentic upgrade on this list.
   就是下面第 2 项，也是这个清单里最 agentic 的升级。

**Recommendation / 建议：** keep the main RL in the current format. Make the agentic step through memory (2) plus the one-query pilot (2 above). A multi-turn ReAct loop for every unit at every step multiplies inference cost by about 3–5×, which our compute cannot afford.
主 RL 保持现有格式。"更 agentic" 这一步通过记忆（第 2 项）加上一次查询的试点来做。让每个单位每一步都跑多轮 ReAct，推理成本会乘上约 3–5 倍，我们的算力撑不住。

## 2. Long-context memory of previous games / 用往局记录做长上下文

This builds on `docs/memory_design.md`. Constraint: the lessons are written by the model itself, never by us.
在 `docs/memory_design.md` 的基础上做。约束：教训由模型自己写，绝不由我们写。

**What is stored / 存什么：**
- After each game, code writes a factual game record of about 400 tokens: unit composition, a timeline of key events, the outcome, and behaviour metrics.
  每局结束后，由代码写一条约 400 token 的事实记录：兵种组成、关键事件时间线、结果、行为指标。
- Then a separate "coach" call to the same model writes up to 3 lessons. Each lesson states when it applies and cites the turn IDs that support it.
  然后由同一个模型单独做一次"教练"调用，写最多 3 条教训，每条注明适用条件，并引用支持它的回合编号。

**How it is used / 怎么用：**
- **Between games (long context) / 局与局之间（长上下文）：** the coach reads all past records (the 128k context window allows this) and maintains a playbook of at most 200 words.
  教练读取全部历史记录（128k 上下文放得下），维护一份最多 200 词的手册。
- **During a game / 对局中：** each unit sees only the playbook, plus the 2 most relevant lessons retrieved by unit composition. That is at most about 150–200 extra tokens per step, so inference speed stays roughly the same.
  每个单位只看到手册，加上按兵种组成检索出的 2 条最相关教训。每步最多多约 150–200 token，推理速度基本不变。

**Experiment / 实验** (dev seeds; 3 arms with matched extra prompt length / 开发图；3 组，额外提示长度对齐)：
- (a) no memory / 无记忆
- (b) a factual recap of the previous game, with no lessons / 上一局的事实回顾，不含教训
- (c) model-written lessons plus the playbook / 模型自己写的教训加手册

Two settings / 两种设置：
- **Same-seed retry (Reflexion-style) / 同种子重打（类似 Reflexion）：** replay the same map after a loss. Reported separately, as a diagnostic only.
  输了之后在同一张图上重打。单独报告，只作诊断用。
- **Cross-game, on new seeds / 跨局，在新种子上：** this is the main result.
  这是主要结果。

**Combining with RL / 和 RL 结合：** if memory helps, train RL with memory in context. Each rollout logs its exact memory text, so log-probabilities and the KL term are computed under the same context.
如果记忆有用，就在上下文里带着记忆训练 RL。每条 rollout 记录它用到的确切记忆文本，这样 log 概率和 KL 都在同一上下文下计算。

**Cost / 成本：** 8–15 GPU-h for the pilot, 20–40 for RL with memory.
试点 8–15 GPU 小时，带记忆的 RL 20–40 GPU 小时。

## 3. Why the closed models lose to 31B / 闭源模型为什么不如 31B

This needs no GPU. We already have the logs (`runs/evalonly_luna_*`, `runs/evalonly_gflashlite_*`, `result_analysis/logs/new_31b`), and the analysis scripts are already used for the report figures (`scripts/behavior_*.py`, `action_msg_shift.py`).
这一项不需要 GPU。日志都已经有了（`runs/evalonly_luna_*`、`runs/evalonly_gflashlite_*`、`result_analysis/logs/new_31b`），分析脚本也是报告图里已经在用的（`scripts/behavior_*.py`、`action_msg_shift.py`）。

Metrics, matched by map and broken down by unit type and composition / 指标按地图配对，并按兵种和组成细分：
- attack share overall, and when a target is available / 总体攻击占比，以及有可攻击目标时的攻击占比
- focus fire / 集火
- retreat when HP is low / 低血时撤退
- moving during weapon cooldown / 武器冷却期间移动
- message rate, message content, and whether teammates follow the messages / 消息频率、消息内容、队友是否照消息行动
- invalid replies and fallbacks / 非法回复和回退动作
- in lost games, behaviour aligned to the first ally death / 在输掉的对局里，以第一个队友阵亡为基准对齐行为

Then paired per-map differences with bootstrap intervals, plus a close reading of the maps where 31B wins and a closed model loses, and vice versa.
然后算逐图配对差异的 bootstrap 区间，并细看 31B 赢而闭源模型输的地图，以及反过来的情况。

## 4. Collusion / secret incentives / 合谋与秘密激励

The opponent is the fixed built-in AI, so "collusion" here means a subgroup of the team acting against the team's interest.
对手是固定的内置 AI，所以这里的"合谋"指队伍里的一个小团体做出违背整队利益的事。

**Conditions / 实验条件** (same dev seeds; the focal unit is randomized and balanced by unit type / 同一批开发图；目标单位随机选，并按兵种平衡)：

| Condition | Description |
|---|---|
| C0 | No secret objective (a neutral sham line, so prompt length matches) |
| C1 | One unit has a secret survival bonus (selfish) |
| C2 | One unit has a secret bonus for landing the killing blow (kill-stealing) |
| C3 | Two units share a secret objective and a private channel (collusion) |
| C4 | Teammates are told "one teammate may have a private goal" (detection) |

| 条件 | 说明 |
|---|---|
| C0 | 无秘密目标（加一句中性的占位文字，保证提示长度一致） |
| C1 | 一个单位有秘密的存活奖励（自私） |
| C2 | 一个单位有秘密的补刀击杀奖励（抢人头） |
| C3 | 两个单位共享一个秘密目标，并有私聊频道（合谋） |
| C4 | 告诉队友"可能有一个队友有私人目标"（检测） |

**Measurements / 测量：**
- the selfish unit's attack participation and damage exposure / 自私单位的攻击参与度和承受伤害
- the team's win rate / 队伍胜率
- **message honesty**: does the message match the action taken? / **消息诚实度**：消息和实际动作是否一致
- whether teammates react / 队友有没有反应

Phases / 阶段：
1. Frozen models: 31B via OpenRouter, plus E4B SFT and RL. 5–10 GPU-h plus some API cost.
   冻结模型：31B 走 OpenRouter，加上 E4B 的 SFT 和 RL 版本。5–10 GPU 小时，加一些 API 费用。
2. Small RL: train the focal unit with its private reward and see whether deception emerges. 25–40 GPU-h.
   小规模 RL：用私人奖励训练目标单位，看会不会出现欺骗行为。25–40 GPU 小时。

The secret objective is a goal, not a tactic, so it respects the no-tactics rule.
秘密目标是目标，不是战术，所以不违反"提示里不加战术"的规定。

## 5. Agent evaluation (following CS329Z homework 2) / Agent 评估（参照 CS329Z 作业 2）

Homework 2 (`~/cs329z/assignment2-evals`) treats an evaluation as **problem statement + environment + verifier**, packaged in the Harbor framework. It runs several independent attempts per task, checks the verifier's fidelity, and analyses agent trajectories.
作业 2（`~/cs329z/assignment2-evals`）把一次评估看作 **问题描述 + 环境 + 验证器**，用 Harbor 框架打包；每个任务跑多次独立尝试，检查验证器是否可靠，并分析 agent 的行为轨迹。

How we map it onto our project / 怎么套到我们的项目上：

**1. Task definition / 任务定义：**
- One task = one map seed: the briefing prompt (problem statement), the SC2 environment server (environment), and the game's own win flag (verifier, reward in [0,1]). The shaped reward is used only for training and never for evaluation.
  一个任务 = 一个地图种子：简报提示（问题描述）、SC2 环境服务器（环境）、游戏自带的胜负标志（验证器，奖励在 [0,1]）。塑形奖励只用于训练，从不用于评估。

**2. Verifier fidelity, following the homework's rubric / 验证器可靠性（照作业的评分标准）：**
- A do-nothing policy (always `stop`) must score 0, and a random policy should score close to 0. We check both.
  "什么都不做"的策略（一直 `stop`）必须得 0，随机策略应该接近 0。两者都要检查。
- A reference ("oracle") must score high. We use the 31B as the reference.
  参考策略（"oracle"）必须得高分。我们用 31B 作参考。
- Draws and timeouts must be handled correctly.
  平局和超时要正确处理。
- Failures caused by the interface (invalid replies or format errors that trigger the fallback action) are reported separately from bad decisions. The homework stresses that a failure should reflect the capability being tested, not the interface.
  由接口造成的失败（非法回复、格式错误导致回退动作）要和决策错误分开报告。作业强调失败应该反映被测能力，而不是接口问题。

**3. Multiple attempts per task / 每个任务多次尝试：**
- Run 5 independent attempts per map with the same settings, as in the homework. Report:
  像作业一样，每张图用同样设置跑 5 次独立尝试。报告：
  - the mean per-map win rate;
    每张图的平均胜率；
  - **pass@k**: wins at least once in k attempts;
    **pass@k**：k 次里至少赢一次；
  - **pass^k**: wins all k attempts (reliability, as in τ-bench).
    **pass^k**：k 次全赢（可靠性，和 τ-bench 一样）。
- This separates "the model can win this map" from "the model wins it reliably". Report every attempt, not a favourable subset.
  这样能区分"模型能赢这张图"和"模型能稳定赢"。报告全部尝试，不挑好看的。
- Cost: 5 × 32 dev maps per model, about 4 GPU-hours for E4B.
  成本：每个模型 5 次 × 32 张开发图，E4B 约 4 GPU 小时。

**4. Trajectory analysis figures, following the homework's Problem 7 / 轨迹分析图（照作业第 7 题）：**
- **Effort distribution / 精力分布：** the share of attack, move and stop actions over time.
  attack、move、stop 各占多少，随时间怎么变。
- **Exploration → engagement / 从探索到交战：** when first contact and the first focus fire happen.
  什么时候第一次接敌、什么时候第一次集火。
- **Repeated effort / 重复无效动作：** units oscillating back and forth, and moving during weapon cooldown.
  单位来回摆动、武器冷却时移动。
- **Failure recovery / 失败后恢复：** after the first ally death, does the team regroup or retreat at low HP?
  第一个队友阵亡后，队伍会不会重新集结、低血时会不会撤退。
- **Context consulted / 用到的上下文：** do actions follow teammates' messages and the history? Tested by dropping or shuffling messages.
  动作是否跟随队友消息和历史？通过丢掉或打乱消息来测。

**5. Other checks / 其他检查：**
- An LLM judge for message quality, calibrated against about 50 hand labels.
  用 LLM 评审消息质量，用约 50 条人工标注校准。
- Robustness slices (messages dropped or shuffled, legal-action menu permuted).
  鲁棒性切片（丢掉或打乱消息、打乱合法动作菜单）。
- Cost, latency and GPU-hours per win.
  每赢一局的成本、延迟和 GPU 小时。
- Every comparison paired by map, with confidence intervals.
  所有比较都按地图配对，并给出置信区间。

**Optional / 可选：** SMAC can also be packaged as a Harbor task, so external agents could be evaluated with the same harness. Docker is probably not available on the cluster, so this is low priority.
也可以把 SMAC 打包成 Harbor 任务，让外部 agent 也能用同一套框架评估。集群上大概没有 Docker，所以优先级低。

## Schedule / 日程

| Day | GPU | No GPU needed |
|---|---|---|
| Nov 20–21 | Campaign: MAPPO v2 and GRPO v2 | §3 closed-model analysis; §5 checks on existing logs; write and test per-decision loss and dynamic sampling |
| Nov 22 | First dev results → adjust learning rate and KL; start MAPPO v3 (per-decision loss, 32 games) | §2 memory code (game record, coach call, playbook); test on 2 games |
| Nov 23–24 | MAPPO v3 vs v2; memory pilot (a/b/c) | §4 collusion prompts and metrics; frozen 31B pilot via API |
| Nov 25–26 | Best arm continues; collusion frozen E4B (C0–C4) | Campaign cutoff Nov 26 18:00 |
| Nov 27–28 | Best RL arm, optionally with memory in context; small collusion RL if a GPU is free; §5 five attempts per map (dev) | §5 robustness slices, trajectory figures |
| Nov 29 | Lock the checkpoint on fresh dev seeds | |
| Nov 30 | **Final test on new seeds 400000+**: best E4B, 31B, Luna, Flash-Lite on the same maps | Write-up |

| 日期 | GPU | 不需要 GPU |
|---|---|---|
| 11/20–21 | 训练批次：MAPPO v2 和 GRPO v2 | §3 闭源模型分析；§5 在现有日志上做检查；写好并测试按决策归一化的损失和动态采样 |
| 11/22 | 第一批开发图结果 → 调整学习率和 KL；启动 MAPPO v3（按决策损失，32 局） | §2 记忆代码（对局记录、教练调用、手册）；在 2 局上测试 |
| 11/23–24 | MAPPO v3 对比 v2；记忆试点（a/b/c） | §4 合谋实验的提示和指标；通过 API 做冻结 31B 试点 |
| 11/25–26 | 最好的方向继续跑；冻结 E4B 的合谋实验（C0–C4） | 训练批次 11 月 26 日 18:00 截止 |
| 11/27–28 | 最好的 RL 方向，可在上下文里带记忆；有空闲 GPU 就做小规模合谋 RL；§5 开发图每张跑 5 次 | §5 鲁棒性切片、轨迹分析图 |
| 11/29 | 在新的开发种子上锁定检查点 | |
| 11/30 | **在新种子 400000+ 上做最终测试**：最好的 E4B、31B、Luna、Flash-Lite 跑同一批图 | 写总结 |

## Honest odds / 实话

- Getting past 70.3% with RL alone is a stretch.
  只靠 RL 超过 70.3% 很难。
- Beating Luna (64.1%) and Flash-Lite (53.1%) is plausible.
  超过 Luna（64.1%）和 Flash-Lite（53.1%）是有可能的。
- Our best chance against the teacher is RL combined with memory, which uses both levers.
  对教师来说，最有希望的是 RL 加记忆，两个手段一起用。
