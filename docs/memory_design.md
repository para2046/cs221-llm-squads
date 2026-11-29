# Long-context experience memory (design, phase 2) / 长上下文经验记忆（设计稿，第二阶段）

Goal: let the model look back over its own past games (actions, outcomes, reward breakdowns) and learn from them **without weight updates**, then compare with, and combine with, RL weight updates.
目标：让模型回看自己过去的对局（动作、结果、奖励分解），在**不更新权重**的情况下吸取经验；再和 RL 权重更新做对比、做结合。

Related work: Reflexion (Shinn et al., 2023, arXiv 2303.11366), ExpeL (Zhao et al., 2023, arXiv 2308.10144), Voyager skill library (Wang et al., 2023, arXiv 2305.16291).

## 1. What is stored / 存什么

After every game, one **game record** (JSON, ~300-600 tokens), written by code, not the model:
每局结束后，由代码（不是模型）写一条对局记录：
- setting: unit types on both sides, start positions (coarse: "we west, they east"), brief/channel.
  设置：双方兵种、起始位置（粗略）、说明和通信方式。
- outcome: win/loss/draw, steps, units lost/killed, SMAC return, shaped-reward parts (hp, kill, death, outcome, focus).
  结果：胜/负/平、步数、阵亡和击杀、SMAC return、各项奖励分解。
- timeline of key events: first contact, each kill and death with step and unit types, who focused whom.
  关键事件时间线：首次接敌、每次击杀和阵亡（步数、兵种）、谁集火了谁。
- behaviour metrics: attack share, focus rate, moves during cooldown, focus/plan messages used.
  行为指标：攻击占比、集火率、冷却中移动、focus/plan 的使用。

Then one **lesson** (≤60 words), written by the model itself in a separate "coach" call that reads the record:
然后由模型自己在一次单独的"教练"调用里读这条记录，写一条教训（≤60 词）：
"What decided this game? What should the team do differently next time?"

## 2. How it is used / 怎么用

Two levels, so per-step inference stays fast:
分两层，保证每步推理仍然快：
- **Between games (long context) / 局与局之间（长上下文）**：a coach call reads ALL past game records and lessons (tens of thousands of tokens; Gemma 4 E4B has a 128k window) plus the aggregate statistics (win rate by unit mix, which tactics correlated with winning), and writes a **team playbook** (≤200 words).
  教练调用读取**全部**历史对局记录和教训（几万 token；Gemma 4 E4B 支持 128k 上下文）以及汇总统计（按兵种组合的胜率、哪些打法和胜利相关），写出一份**团队战术手册**（≤200 词）。
- **During a game (short) / 对局中（短）**：the playbook is appended to every unit's system prompt. No per-step retrieval, so each step costs only ~200 extra tokens.
  手册加进每个单位的系统指令。对局中不做检索，每步只多约 200 token。
- Optional retrieval / 可选检索：add the 2 most similar past games (same unit mix) as short examples.
  加入兵种组合最相似的 2 局过去对局作为简短例子。

## 3. Experiments / 实验

Same seeds, 40-80 games in sequence (memory grows as games are played):
同样的种子，按顺序打 40-80 局（记忆随对局增长）：
1. no memory (baseline) / 无记忆（基线）
2. records only (playbook from statistics, no lessons) / 只有记录
3. records + model-written lessons + playbook / 记录 + 模型写的教训 + 手册
4. memory + RL-trained weights (combined) / 记忆 + RL 训练后的权重

Measure: win rate in windows of 10 games (a learning curve without weight updates), and whether the playbook's advice shows up in behaviour metrics (e.g. focus rate rises after the playbook says "focus").
指标：每 10 局一个窗口的胜率（不更新权重的学习曲线），以及手册的建议是否体现在行为指标里（比如手册说"集火"之后集火率是否上升）。

(Superseded Nov 23: no shuffled control, see §5–6.) Controls: a shuffled-memory control (records from other unit mixes) to check the gain comes from relevant experience, not just longer prompts.
对照：打乱的记忆（来自其他兵种组合的记录），检验提升来自相关经验，而不只是提示变长。

## 4. Implementation sketch / 实现要点

- `smac_llm/memory.py`: `GameRecord.from_episode(log)`, `coach_lesson(record)`, `playbook(records)`; storage `runs/<run>/memory.jsonl`.
- `Game(..., playbook=str)` appends it to the system prompt; `play.py --memory runs/<run>/memory.jsonl --coach-model <spec>`.
- Works for API models (gpt-oss, 31B) and for the 4B on the GPU (coach = same model, or a stronger API model as an ablation).
  API 模型和 GPU 上的 4B 都适用（教练用同一个模型，或者用更强的 API 模型作消融）。

Status: design only; to be built after phase 1 (D1-D3 + self-play RL).
状态：仅设计；第一阶段结束后实现。

## 5. Revision, Nov 23 (user): team memory + per-role / per-unit memory ("persona" memory) / 修订：团队记忆 + 角色 / 个人记忆

When an agent is activated, it should see memory that belongs to **it**, not only the team's. Three levels; every lesson is written by the model itself in "coach" calls (no tactics from us).
每个 agent 被激活时，看到的应该是属于**它自己**的记忆，而不只是团队的。分三层；每条经验都由模型自己在"教练"调用里写（不含我们的战术）。

| Level | What is stored | Written by | Who sees it | Budget |
|---|---|---|---|---|
| **Team / 团队** | per-game team record (lineups, timeline of contacts / kills / deaths, outcome) → team playbook | 1 coach call over all team records | every unit | ≤200 words |
| **Role / 角色** (zealot, stalker, colossus) | for each past game, the trajectories of the units of that type: own HP over time, actions taken, damage dealt and taken, when it died, its messages and whether teammates followed them | 1 coach call per role, reading only that role's records, written in the first person ("as a stalker, I ...") | units of that type: a persona that carries over from game to game | ≤100 words |
| **Individual / 个人** | the unit's own previous attempt **on the same map** (same slot, same spawn): what it did and what happened to it, plus its own one-line lesson | the unit itself, right after the game | that unit, in the same-map retry setting | ≤80 words |

| 层级 | 存什么 | 谁写 | 谁能看到 | 长度上限 |
|---|---|---|---|---|
| **团队** | 每局的团队记录（双方兵种、接敌/击杀/阵亡的时间线、结果）→ 团队手册 | 一次教练调用，读全部团队记录 | 所有单位 | ≤200 词 |
| **角色**（狂热者、追猎者、巨像） | 每局里这个兵种的单位的轨迹：自己的 HP 变化、做过的动作、造成和受到的伤害、什么时候阵亡、发了什么消息、队友有没有照做 | 每个兵种一次教练调用，只读这个兵种的记录，用第一人称写（"作为追猎者，我……"） | 这个兵种的单位：一个跨局延续的人设 | ≤100 词 |
| **个人** | 这个单位**在同一张图上**上一次的尝试（同一个位置、同一个出生点）：它做了什么、结果如何，加上它自己的一句话经验 | 单位自己，赛后马上写 | 这个单位，在同图重打的设置下 | ≤80 词 |

Why role = persona: agent ids are not persistent. a0 is a zealot on one map and a colossus on the next, so a cross-game "individual" is only meaningful as a role. On the same map (retry), the slot is the same unit, so it gets a truly individual memory.
为什么用角色当人设：agent 编号不固定。a0 这张图是狂热者，下张图可能是巨像，所以跨局的"个人"记忆只能以角色为单位才有意义。在同一张图上（重打），同一个位置就是同一个单位，所以它能有真正属于自己的个人记忆。

Prompt per step: system prompt + [team playbook] + [role notes for my type] (+ [my last attempt here] in retry). That is about 400–500 extra tokens. No retrieval during the game.
每一步的提示：系统提示 + [团队手册] + [我这个兵种的角色笔记]（重打时再加 [我上次在这里的尝试]）。大约多 400–500 token。对局中不做检索。

Coach calls per game: 1 team + up to 3 role + 5 individual short notes, about 9 short generations. They run on the same GPU model, between games.
每局的教练调用：1 次团队 + 最多 3 次角色 + 5 条个人短笔记，大约 9 次短生成，在两局之间用同一个 GPU 上的模型跑。

### Experiment arms / 实验组

1. no memory / 无记忆
2. team only / 只有团队记忆
3. team + role / 团队 + 角色
4. team + role + individual (same-map retry) / 团队 + 角色 + 个人（同图重打）

Control / 对照：a **factual recap of matched length** (records only, no lessons): tests whether self-written lessons add anything beyond facts. (A shuffled-memory control was dropped, Nov 23, user decision.)
**长度相同的事实回顾**（只有记录、没有经验）：检验自己写的经验是否比单纯事实多带来了什么。（打乱记忆的对照已取消，11 月 23 日用户决定。）

Model: the best trained player. Settings: cross-game on new dev maps (main result) and same-map retry (diagnostic).
模型：训练得最好的玩家。设置：在新开发图上跨局（主要结果）和同图重打（诊断）。

Measure / 测量：
- win rate, paired by map / 胜率，按图配对
- per-role behaviour change, i.e. whether a role's notes show up in that role's behaviour / 每个兵种的行为变化，即角色笔记有没有体现在这个兵种的行为里
- memory length and cost / 记忆长度和成本

## 6. Standard format and protocol (v1, Nov 23) / 标准格式与流程

**Storage: JSONL with a fixed schema** (`runs/<memory_run>/memory.jsonl`, one object per line, `"schema": "mem.v1"`).
**存储：固定 schema 的 JSONL**（`runs/<memory_run>/memory.jsonl`，每行一个对象，`"schema": "mem.v1"`）。

1. `game_record`, written by **code** after every game (factual, never by the model):
   `game_record`，每局之后由**代码**写（纯事实，从不由模型写）：
```json
{"schema": "mem.v1", "kind": "game_record", "game": 17, "map_seed": 100143, "model": "awr_unit",
 "lineup": {"allies": ["stalker", "stalker", "zealot", "zealot", "colossus"], "enemies": ["..."]},
 "outcome": {"won": true, "steps": 58, "units_lost": 2, "units_killed": 5},
 "timeline": [{"t": 9, "event": "first_contact"}, {"t": 14, "event": "kill", "by": "a1", "target": "e3:zealot"},
              {"t": 21, "event": "death", "unit": "a3:zealot"}],
 "units": [{"slot": "a0", "type": "stalker", "survived": true, "death_t": null, "damage_dealt": 0.31,
            "damage_taken": 0.40, "actions": {"attack": 38, "move": 17, "stop": 3},
            "msgs_sent": 41, "msgs_followed": 0.62}]}
```
2. `team_note`, `role_note`, `unit_note`, written by the **model** in coach calls. The coach must reply in JSON with fixed fields and word caps, just like the action format. An invalid reply leaves the previous note unchanged and is counted.
   `team_note`、`role_note`、`unit_note`，由**模型**在教练调用里写。教练必须用固定字段、限字数的 JSON 回复，和动作格式一样。回复不合法时保留上一版笔记，并计数。
```json
{"schema": "mem.v1", "kind": "team_note", "after_game": 17, "playbook": "<= 200 words"}
{"schema": "mem.v1", "kind": "role_note", "role": "stalker", "after_game": 17, "notes": "<= 100 words, first person"}
{"schema": "mem.v1", "kind": "unit_note", "map_seed": 100143, "slot": "a0", "note": "<= 80 words, first person"}
```

**What the agent sees: plain text with fixed headers**, appended once to the system prompt (constant within a game):
**agent 看到的：带固定标题的纯文本**，在系统提示末尾加一次（一局之内不变）：
```
TEAM NOTES (written by your team after 17 past games):
<playbook>
YOUR ROLE NOTES (stalker, written by stalkers on your team):
<notes>
YOUR LAST ATTEMPT ON THIS MAP:          (only in the same-map retry setting)
<note>
```
Plain text keeps the agent's observation format unchanged (observations are text), and the JSON reply format stays the only JSON the agent writes during play.
用纯文本不会改变 agent 的观察格式（观察本来就是文字），而且对局中 agent 写的 JSON 仍然只有动作回复。

**Update cadence and evaluation protocol (standardized) / 更新频率和评测流程（标准化）：**
1. **Experience phase / 积累阶段：** play 64 games in a fixed order on experience maps **100128–100191**. These are dev seeds outside DEV-128 and disjoint from TEST-256. After **every** game: write the `game_record`, then 1 team + ≤3 role coach calls (+5 unit notes in the retry setting).
   在积累用的地图 **100128–100191** 上按固定顺序打 64 局。这些是 DEV-128 之外的开发种子，和 TEST-256 不重叠。**每**局之后：写 `game_record`，再做 1 次团队 + 最多 3 次角色的教练调用（重打设置下再加 5 条单位笔记）。
2. **Freeze / 冻结：** the memory bank is frozen. The final `team_note` and `role_note`s are what the agents see at test time.
   记忆库冻结。最后一版 `team_note` 和各 `role_note` 就是测试时 agent 看到的内容。
3. **Test / 测试：** TEST-256 (s0) with the frozen memory, paired with the same model without memory. Everything else follows the standard protocol (`docs/experiment_protocol.md`).
   用冻结的记忆在 TEST-256（s0）上测，和同一个模型不带记忆的结果配对比较。其他都按标准协议（`docs/experiment_protocol.md`）。
4. **Learning curve (secondary) / 学习曲线（次要）：** win rate in blocks of 16 games during the experience phase.
   积累阶段每 16 局一个区间的胜率。
5. **Same-map retry (diagnostic) / 同图重打（诊断）：** 64 maps × 2 attempts. The second attempt sees the unit notes from the first. Reported separately.
   64 张图 × 2 次尝试，第二次能看到第一次留下的单位笔记，单独报告。

Arms (all on the same model, same maps, same seeds): none / team / team+role / team+role+individual (retry only) / factual recap (length-matched control).
各组（同一个模型、同样的图、同样的种子）：无 / 团队 / 团队+角色 / 团队+角色+个人（仅重打）/ 事实回顾（长度对齐的对照）。
