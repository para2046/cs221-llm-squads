# Agent evaluation design (following CS329Z homework 2) / Agent 评估设计（参照 CS329Z 作业 2）

Source: the homework 2 handout (`~/cs329z/assignment2-evals/cs329z_assignment2_evaluation.pdf`).
依据：作业 2 讲义（`~/cs329z/assignment2-evals/cs329z_assignment2_evaluation.pdf`）。

The handout frames an evaluation in three parts:
讲义把一次评估分成三部分：
- **problem statement / 问题描述**
- **environment / 环境**: the agent acts and observes over many turns. / agent 在多轮中行动并观察。
- **verification / 验证**: a reward in [0,1]. / 给出 [0,1] 之间的奖励。

What it grades / 它考察的是：
- **Reproducibility / 可复现性**
- **Verifier fidelity / 验证器可靠性：** doing nothing scores 0; the reference solution scores 1; incomplete or wrong solutions are rejected; correct alternatives are accepted.
  什么都不做得 0 分；参考解得 1 分；不完整或错误的解被拒绝；不同但正确的解法被接受。
- **Difficulty / 难度：** failures must reflect the capability being tested, not ambiguity or fragile infrastructure.
  失败必须反映被测能力，而不是题意含糊或基础设施不稳定。
- **Several independent attempts / 多次独立尝试：** all of them reported.
  全部报告。
- **Trajectory analysis / 轨迹分析：** effort distribution, exploration → implementation, repeated effort, failure recovery, context consulted.
  精力分布、从探索到实现、重复无效动作、失败后恢复、用到的上下文。

## Mapping to our project / 映射到我们的项目

| Homework 2 concept | Ours |
|---|---|
| Problem statement | The unified briefing prompt plus each step's observation |
| Environment | The SC2 server: SMACv2 10gen_protoss 5v5, built-in AI at difficulty 7, one seed per task |
| Verifier | The game's `battle_won` flag (binary). The shaped reward is for training only and is never used to evaluate |
| Oracle | No perfect oracle exists. Instead we use a ladder of reference agents (A2) |
| 5 attempts | k attempts per map: pass@k and pass^k (A3) |

| 作业 2 的概念 | 我们的对应 |
|---|---|
| 问题描述 | 统一的简报提示，加上每一步的观察 |
| 环境 | SC2 服务器：SMACv2 10gen_protoss 5v5，内置 AI 难度 7，每个任务一个种子 |
| 验证器 | 游戏的 `battle_won` 标志（二值）。塑形奖励只用于训练，从不用于评估 |
| Oracle（参考解） | 没有完美的参考解，改用一组参考 agent 组成的阶梯（A2） |
| 5 次尝试 | 每张图跑 k 次：pass@k 和 pass^k（A3） |

## A. What to measure / 测什么

### A1. Verifier fidelity / 验证器可靠性

- **Null agent / 空策略：** an always-`stop` policy must win 0%. A random policy should win close to 0%.
  一直 `stop` 的策略胜率必须是 0%，随机策略应接近 0%。
- **Infrastructure failures are not model failures / 基础设施故障不算模型失败：**
  - API errors (e.g. 402 out of credit) are dropped and the map is replayed. This is already done in `scripts/same_maps_table.py`.
    API 错误（例如 402 余额不足）的对局要丢掉并重打该图。`scripts/same_maps_table.py` 已经这样做了。
  - Evidence: Gemini Flash-Lite won 2 of 8 games that contained API errors, and 4 of 8 clean replays of the same maps. Scoring the error games would have lowered its score by about 3 points.
    证据：Gemini Flash-Lite 在 8 局含 API 错误的对局里赢了 2 局，同样 8 张图的干净重打赢了 4 局。如果把出错的对局算进去，它的分数会低约 3 个点。
- **Interface failures vs decision failures / 接口失败和决策失败分开：**
  - Report the invalid-reply rate (the fallback action used) separately from the win rate.
    把非法回复率（触发回退动作）和胜率分开报告。
  - Report format repairs separately too: 97% of the 31B's replies are wrapped in a ```json code fence, which the parser accepts.
    格式修复也单独报告：31B 有 97% 的回复包在 ```json 代码块里，解析器能接受。

| Model | Invalid (all 64 test games) |
|---|---|
| E4B untrained | 5.5% |
| E4B SFT | 0.30% |
| E4B MAPPO | 0.01% |
| Gemma 31B | 0.62% |
| GPT-5.6 Luna | 0.06% |

| 模型 | 非法回复率（全部 64 局测试） |
|---|---|
| E4B 未训练 | 5.5% |
| E4B SFT | 0.30% |
| E4B MAPPO | 0.01% |
| Gemma 31B | 0.62% |
| GPT-5.6 Luna | 0.06% |

### A2. Reference ladder (instead of an oracle) / 参考阶梯（代替 oracle）

All agents play the same 64 test maps / 所有 agent 都在同一批 64 张测试图上跑：

| Group | Agents |
|---|---|
| Rule-based | `stop`, `random`, and the scripted heuristics in `smac_llm/run.py` (`scripted`, `focus_local`, `kite_local`) |
| E4B | untrained, SFT, MAPPO |
| Large models | Gemma 31B, GPT-5.6 Luna, Gemini Flash-Lite |

| 类别 | Agent |
|---|---|
| 规则型 | `stop`、`random`，以及 `smac_llm/run.py` 里的脚本策略（`scripted`、`focus_local`、`kite_local`） |
| E4B | 未训练、SFT、MAPPO |
| 大模型 | Gemma 31B、GPT-5.6 Luna、Gemini Flash-Lite |

The rule-based agents need no credits and no GPU (CPU only). They answer an important question: how hard is this task without an LLM? If a simple focus-fire script wins 60%, the LLM numbers mean something quite different.
规则型 agent 不需要额度也不需要 GPU（只用 CPU）。它们回答一个重要问题：不用 LLM，这个任务有多难？如果一个简单的集火脚本就能赢 60%，LLM 的数字含义就完全不同了。

### A3. Reliability: k attempts per map / 可靠性：每张图跑 k 次

Today every model plays each map once (one Luna map has 2 plays). So a single sample cannot separate sampling noise from real differences between models.
现在每个模型每张图只跑一次（Luna 有一张图跑了 2 次），所以单个样本分不清是采样噪声还是模型真的有差别。

Per map, report / 每张图报告：
- the win rate over k attempts / k 次的胜率
- **pass@k**: won at least once / **pass@k**：至少赢一次
- **pass^k**: won every time (as in τ-bench) / **pass^k**：每次都赢（和 τ-bench 一样）

Then classify maps as "always won", "sometimes won" and "never won", and analyse the "sometimes" maps, where decision quality decides the outcome.
然后把图分成"总能赢""有时赢""从不赢"，重点分析"有时赢"的图，因为那里是决策质量决定胜负。

Cost / 成本：
- E4B: 5 attempts × 32 dev maps is about 4 GPU-hours. Free on our own GPUs, but it competes with the RL campaign.
  E4B：5 次 × 32 张开发图约 4 GPU 小时。用我们自己的 GPU 免费，但会和 RL 训练抢资源。
- Closed models need credits.
  闭源模型需要额度。

### A4. Trajectory analysis (homework 2, Problem 7) / 轨迹分析（作业 2 第 7 题）

Everything here comes from existing logs, CPU only / 全部来自现有日志，只用 CPU：

| Homework 2 figure | Our measurement |
|---|---|
| Effort distribution | Shares of attack, move and stop, by game phase |
| Exploration → implementation | Step of first contact, and of the first focus fire |
| Repeated effort | Back-and-forth moves; moving during weapon cooldown when a target is in range |
| Failure recovery | After the first ally death: regroup, retreat at low HP, or switch target |
| Context consulted | Whether actions follow teammates' messages (target named in a message → attacked next step); the effect of history (from the existing ablation) |

| 作业 2 的图 | 我们的测量 |
|---|---|
| 精力分布 | 按对局阶段，attack、move、stop 各占多少 |
| 从探索到实现 | 第一次接敌的步数，以及第一次集火的步数 |
| 重复无效动作 | 来回移动；有目标在射程内时却在武器冷却期间移动 |
| 失败后恢复 | 第一个队友阵亡之后：重新集结、低血撤退，还是换目标 |
| 用到的上下文 | 动作是否跟随队友消息（消息里点名的目标下一步是否被攻击）；历史的作用（来自已有的消融实验） |

Much of this already exists in `result_analysis/scripts` (behaviour shift, action–message shift, win/loss features). It needs to be reorganised into the homework's five questions.
这些很多已经在 `result_analysis/scripts` 里有了（行为变化、动作与消息的变化、胜负特征），需要按作业的五个问题重新组织。

### A5. Cost and efficiency / 成本和效率

Measured from the existing logs (per game) / 从现有日志测得（每局）：

| Model | Input tokens | Output tokens | Median latency per decision |
|---|---|---|---|
| Gemma 31B | ~0.9M | 13k | 0.48 s |
| GPT-5.6 Luna | ~0.8M | **69k** (reasoning) | 2.79 s |
| Gemini Flash-Lite | ~0.7M | 13k | 0.82 s |

| 模型 | 输入 token | 输出 token | 每次决策的延迟中位数 |
|---|---|---|---|
| Gemma 31B | 约 0.9M | 1.3 万 | 0.48 秒 |
| GPT-5.6 Luna | 约 0.8M | **6.9 万**（推理） | 2.79 秒 |
| Gemini Flash-Lite | 约 0.7M | 1.3 万 | 0.82 秒 |

- For E4B we report GPU-seconds per game.
  E4B 报告每局的 GPU 秒数。
- Headline efficiency metric: win per dollar or per GPU-hour.
  主要效率指标：每美元或每 GPU 小时赢多少局。

### A6. Process quality (messages) / 过程质量（消息）

- **Rule-based first, free / 先用规则检查（免费）：**
  - is a target named in a message actually visible to the sender? / 消息里点名的目标，发送方是否真的看得见？
  - is the message consistent with the sender's own action? / 消息和发送方自己的动作是否一致？
  - is it followed by teammates? / 队友是否照做？
- **LLM judge, later when credits are available / 有额度后再用 LLM 评审：** grounding and actionability, judged only from what the sender could see, and calibrated against about 50 hand labels.
  只依据发送方能看到的信息，评判消息是否有据、是否可执行，并用约 50 条人工标注校准。

### A7. Robustness / 鲁棒性

For E4B only, on our GPUs / 只做 E4B，用我们的 GPU：
- messages dropped / 去掉消息
- messages shuffled between teammates / 在队友之间打乱消息
- legal-action menu permuted / 打乱合法动作菜单的顺序
- history removed / 去掉历史

Report the paired change in win rate for each.
每项报告胜率的配对变化。

### A8. Reporting rules / 报告规则

- Every comparison paired by map, with McNemar or bootstrap confidence intervals.
  所有比较都按地图配对，并给出 McNemar 或 bootstrap 置信区间。
- Report every attempt.
  报告全部尝试。
- Select checkpoints on dev maps only; the final test uses a fresh seed set.
  检查点只在开发图上选；最终测试用一套新的种子。

## B. What can be done now, with no API credits / 现在不用 API 额度能做的

| Item | Needs | Status |
|---|---|---|
| A1 null agents and rule-based ladder on the 64 test maps | CPU only (barley CPU job) | ready to run |
| A1 failure split; A4 trajectory figures; A5 cost table; A6 rule checks | CPU, existing logs | ready |
| A3 reliability for E4B; A7 robustness | GPU (competes with RL) | schedule Nov 27–28 |
| A3 for closed models; A6 LLM judge | API credits | deferred |

| 项目 | 需要 | 状态 |
|---|---|---|
| A1 空策略，以及在 64 张测试图上跑规则型阶梯 | 只用 CPU（barley 的 CPU 作业） | 可以跑了 |
| A1 失败拆分；A4 轨迹图；A5 成本表；A6 规则检查 | CPU，现有日志 | 可以做了 |
| A3 E4B 的可靠性；A7 鲁棒性 | GPU（和 RL 抢资源） | 排在 11/27–28 |
| A3 闭源模型部分；A6 LLM 评审 | API 额度 | 推迟 |

## C. Fit into the CS221 final report / 放进 CS221 期末报告

Proposed new section, "Evaluating the agents", about 1 page / 建议新增一节"评估这些 agent"，约 1 页：
1. **Evaluation protocol table / 评估协议表：** task, verifier and failure handling (A1). / 任务、验证器、故障处理（A1）。
2. **Reference ladder / 参考阶梯：** a bar chart of win rate per agent, from `stop` up to the 31B (A2). / 每个 agent 胜率的柱状图，从 `stop` 到 31B（A2）。
3. **Reliability / 可靠性：** the pass^k and per-map consistency plot for E4B models (A3). / E4B 模型的 pass^k 和逐图一致性图（A3）。
4. **Trajectory figures / 轨迹图：** two or three, including failure recovery and context consulted (A4). / 两到三张，包括失败后恢复和用到的上下文（A4）。
5. **Cost / 成本：** a cost-vs-win scatter (A5). / 成本对胜率的散点图（A5）。
