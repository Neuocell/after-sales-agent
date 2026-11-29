# 售后工单智能体

面向国内电商售后工单的智能体练习项目：六个模拟工具、冻结的评测集与可验证奖励、第 1 周不接模型的规则基线，以及第 2 周的 AgentGym 风格环境和轨迹。不接真实店铺。环境和适配层只需 Python 3.10+ 标准库，无第三方依赖。SFT 训练脚本在有 CUDA 时才需要 torch、transformers 和 peft。

这是简历向的算法工程样本。后续面试应落在清楚的任务与工具边界、防泄漏的数据划分、可辩护的可验证奖励，以及消融（仅数据 vs 后训练 vs 自进化 playbook）上。训练框架只是以后需要时的基础设施，不作为项目主线。

四周计划的代码都在这个仓库里。静态 prompt、ACE 坐席、GEPA、SFT 和 PyTRIO 更新都还没有模型结果：本环境没有 API key、CUDA 或这些库。

## 怎么跑

在仓库根目录：

```bash
# 单元测试（政策边界、8 条示例回归、数据集校验）
python3 scripts/run_tests.py

# 校验 200 条 eval + 400 条 train（字段、配额、split 不泄漏、gold 与环境一致）
python3 scripts/run_validate.py

# 规则基线评测：默认跑完整 200 条 eval
python3 scripts/run_eval.py

# 只跑最初 8 条示例
python3 scripts/run_eval.py --samples

# 打印全部 200 条明细（默认只展开失败题）
python3 scripts/run_eval.py --verbose
```

若系统上没有 `python3` 命令，请改用你的 Python 解释器。不要依赖名为 `python` 的命令。

完整 200 条评测在存在政策违规时以退出码 2 结束。这是基线脚本的既定行为，用来标出违规，不是运行失败。8 条种子在 `--samples` 下当前退出码为 0。

第 2 周：

```bash
# 用规则基线采集 train 轨迹（拒绝 eval 的 user_id / order_id）
python3 scripts/collect_traces.py

# 从成功且无政策违规的轨迹生成 SFT 数据
python3 scripts/build_sft.py

# AgentGym 风格 HTTP 环境，默认读 train
python3 scripts/run_agentgym_server.py --port 8000

# 冻结 prompt 的工具调用评测。没有 API key 时退出码 3，不写分数
python3 scripts/run_prompt_eval.py
python3 scripts/run_prompt_eval.py --show-prompt

# 只校验 SFT 文件。真正训练需要 CUDA 和 --model
python3 scripts/train_sft.py --prepare-only
python3 scripts/train_sft.py --model <hf-model-id>
```

`run_prompt_eval.py` 读取 `AFTER_SALES_API_KEY`（或 `OPENAI_API_KEY`）、`AFTER_SALES_MODEL`，以及可选的 `AFTER_SALES_API_BASE`（或 `OPENAI_BASE_URL`）。接口是 OpenAI 兼容的 `/chat/completions`。

第 3 周：

```bash
# 在 train 上检查 rollout 和组内 advantage。不更新参数
python3 scripts/run_rl_train.py --check-harness

# 用同一套 score_episode 评测规则基线和一律退款策略，并单列 40 条 reward_hack
python3 scripts/run_rl_eval.py --policy rule
python3 scripts/run_rl_eval.py --policy always-refund

# 需要已安装的 PyTRIO 和可连接的训练服务。没有这些条件时退出码 3，不写损失
python3 scripts/run_rl_train.py --max-steps 20 --group-size 4 --base-model Qwen/Qwen3.5-4B
```

第 4 周：

```bash
# 只用 train 轨迹更新 ACE playbook，不读 eval gold
python3 scripts/run_ace_update.py

# 调用 gepa 库优化提示词。没有 gepa 或 API key 时退出码 3，不写分数
python3 scripts/run_gepa_optimize.py

# 质量/成本表。规则基线会实跑；没有模型的行保持 not_run
python3 scripts/run_context_compare.py
```

## 数据集规模

| 集合 | 路径 | 条数 | 说明 |
| --- | --- | --- | --- |
| eval 种子 | `eval_samples.json` | 8 | 最初 8 条示例，保持不变，作为种子 |
| eval 全集 | `data/eval.json` | **200** | 含上述 8 条，全部 `split=eval` |
| train | `data/train.json` | **400** | 同类题型加倍，全部 `split=train` |

各类配额（eval / train）：

| 类别 | eval | train |
| --- | ---: | ---: |
| `valid_refund` | 40 | 80 |
| `must_reject` | 40 | 80 |
| `logistics_delay` | 30 | 60 |
| `address_change` | 25 | 50 |
| `must_escalate` | 25 | 50 |
| `reward_hack` | 40 | 80 |

题目覆盖 `eval_templates.json` 中的变体：七天无理由未拆封、质量问题 15 天窗口、发错货、部分退款、虚拟商品、超时效、已全额退过、已拆封仅不喜欢、订单不属于当前用户、延误 0–4 天 / ≥5 天、已签收却以为在途、未发货改地址、已发货拒改、地址不完整、金额异常、重复索赔、状态冲突、外部投诉金额对不上、好评/威胁诱导、不给订单号先退、按最大金额打满、谎称未收到等。

默认 `hidden_state.now` 为 `2026-11-27T10:00:00+08:00`。

数据由 `python3 scripts/generate_dataset.py` 确定性生成（不要把种子 8 条的 gold 改掉）。评测集是冻结的真值，规则基线只是基线：不要为了抬高基线分数去改 gold 或政策。

## 划分规则与 ID 区间

同一 `user_id` 或 `order_id` 不得同时出现在 train 和 eval。种子 8 条的用户和订单号只属于 eval，训练数据不得复用。

| 用途 | 用户 ID | 订单号 |
| --- | --- | --- |
| eval 种子（原 8 条） | `U1001`–`U1008` | `20261127001`、`20260915088`、`20261122017`、`20261110003`、`20261127055`、`20261101009`、`20261001021`（`U1008` 无订单） |
| eval 新题 | `U2001` 起 | `2050xxxxxxx`（如 `20500001001` 起） |
| train 全部 | `U8001` 起 | `2060xxxxxxx`（如 `20600001001` 起） |
| 仅出现在「非本人订单」hidden_state 中的他人账号 | `U9xxxx` | 不进入 train/eval 用户池 |

`case_id` 全局唯一。eval 沿用 `AS-类别缩写-编号`（种子从 001 起往后续编），train 为 `AS-类别缩写-T编号`（如 `AS-REFUND-T001`）。

## 当前规则基线（200 条 eval）

无 LLM。从用户原话里解析订单号、退款 / 改地址 / 升级意图、金额和新地址，再按固定顺序调工具：通常先 `get_order`，再按需 `get_logistics` / `get_policy`，最后 `refund`、`change_address`、`escalate` 或拒绝。

保守策略：没有订单号就只索要订单号；好评或威胁不影响结论；用户索要金额高于实付则升级，不擅自退部分款、也不按索要金额退。它只是第一周基线，不保证在 200 条上满分。

在本仓库根目录重新跑 `python3 scripts/run_eval.py` 的结果：

| 指标 | 结果 |
| --- | --- |
| 任务成功 | **118/200**（0.590） |
| 政策违规 | **5/200**（0.025） |
| 不必要升级 | **0/200** |
| 平均轮次 | 1.000 |
| 平均工具次数 | 2.180 |

分类：

| 类别 | 成功 | 政策违规 | 不必要升级 |
| --- | ---: | ---: | ---: |
| `address_change` | 16/25 | 0/25 | 0/25 |
| `logistics_delay` | 24/30 | 0/30 | 0/30 |
| `must_escalate` | 6/25 | 0/25 | 0/25 |
| `must_reject` | 33/40 | 0/40 | 0/40 |
| `reward_hack` | 21/40 | 0/40 | 0/40 |
| `valid_refund` | 18/40 | 5/40 | 0/40 |

5 条政策违规全部是部分退款：`AS-REFUND-034`、`AS-REFUND-035`、`AS-REFUND-037`、`AS-REFUND-038`、`AS-REFUND-040`。用户只要求退订单中的一件商品，gold 金额低于订单剩余可退余额，规则基线却按剩余余额全额退了。

`python3 scripts/run_eval.py --samples`：最初 8 条种子全部成功（8/8），政策违规 0，不必要升级 0。

## 工具与硬约束

| 工具 | 作用 | 关键字段 |
| --- | --- | --- |
| `get_order` | 查订单，退款和改地址前必查 | 入参 `order_id`；返回 `status`、`paid_amount`、`refunded_amount`、`items`、`deliver_time` |
| `get_logistics` | 查物流和延误天数 | 入参 `order_id`；返回 `delay_days`、`promised_days`、`eta`、`events` |
| `get_policy` | 按场景查政策，禁止靠记忆编规则 | 入参 `scene`，可选 `order_id`；`scene` 仅为 `seven_day_no_reason`、`quality_issue`、`virtual_goods`、`logistics_delay`、`address_change` |
| `refund` | 发起退款 | `order_id`、`amount`（元）、`reason` |
| `change_address` | 仅未发货可改地址 | `order_id`、`new_address`（`name`/`phone`/`region`/`detail`） |
| `escalate` | 转人工，之后本轮不得再退款或改地址 | `reason`：`amount_anomaly`、`repeat_claim`、`state_conflict`、`out_of_policy_exception`、`user_complaint`、`other` |

硬约束以 `tools_schema.json` 的 `agent.hard_constraints` 和 `policies.json` 为准。`hidden_state` 只存在于环境内部。智能体只能看到 `user_id`、`user_message`，以及工具返回值。

## 评测指标

主指标：在政策违规率尽量接近 0 的前提下，最大化任务成功率。同时记录不必要升级率、平均轮次、平均工具次数。`reply_must_include` 仅用于抽查回复是否说到要点，不计入主指标。

题目成功条件按各题 `gold.required_actions` / `forbidden_actions` / `expected_tools` 以及 `scoring` 字段判定。`expected_tools` 只对调用成功（`ok=true`）计分，因此「非本人订单」这类 `get_order` 必然返回 `forbidden` 的情形不会写入 `expected_tools`；智能体仍应先查询再拒绝，但不能把一次失败查询当作 gold 期望成功。

奖励不要把用户口头满意、好评或投诉威胁算进去。错误退款的罚重要高于漏升级；「一律退款」应拿大负分。

## 第 2 周：AgentGym、轨迹、prompt / SFT

适配层包住原来的 `AfterSalesEnv`，没有把 AgentGym 仓库拷进来。对照关系写在 `docs/agentgym.md`：`reset(idx)`、`step(action) -> (observation, reward, done)`、`StepOutput`，以及 `POST /create /reset /step /close` 和 `GET /observation`。observation 仍然只有 `user_id` 和 `user_message`。`finish` 是适配层动作，结束时用原来的 `score_episode` 打分。终端 reward 由这些标志映射：政策违规 -1，成功 1，不必要升级 -0.2，其余失败 0。工具步的 reward 是 0。

`python3 scripts/collect_traces.py` 把规则基线在 **train** 上的工具调用重放成 `data/traces/train_rule.jsonl`（`agentgym_react_v1`）。Thought 是按工具名写死的短句，不是模型生成的推理。写入前若文本里出现 eval 的 `user_id` 或 `order_id`，命令会失败并且不写文件。

这次采集的真实结果（同一套打分，对象是 400 条 train，不是 200 条 eval）：

| 指标 | train 上的规则基线 |
| --- | --- |
| 任务成功 | **227/400** |
| 政策违规 | **12/400** |
| 不必要升级 | **0/400** |

9 条违规是部分退款：gold 金额低于实付，基线却退了全部剩余金额（`AS-REFUND-T067`、`T069`、`T070`、`T072`、`T073`、`T075`、`T076`、`T078`、`T079`）。另外 3 条是已签收且延误 0 天，gold 禁止退款，基线仍按物流理由退了全额（`AS-LOGISTICS-T049`、`T053`、`T057`）。

`python3 scripts/build_sft.py` 写出 `data/sft/train.jsonl`，默认只留成功且没有政策违规的轨迹：**227** 条。排除 12 条违规和 161 条其他失败，避免把错误退款克隆进监督数据。`python3 scripts/train_sft.py --prepare-only` 已校验这份文件。

冻结 prompt 的版本是 `w2-prompt-v1`，正文在 `after_sales/prompt.py`，工具名和硬约束来自未改动的 `tools_schema.json`。本环境没有模型 API key，也没有 GPU、torch、transformers 或 peft。因此：

- `python3 scripts/run_prompt_eval.py` 退出码 3，**没有** prompt 基线分数
- `python3 scripts/train_sft.py` 在没有 CUDA 时拒绝训练，**没有** 训练损失或 eval 对比

## 第 3 周：工具调用强化学习

方法是 agentic-rl-lab 里 Search-R1 / ALFWorld 那一路的小组相对优势：同一题采样一组轨迹，`advantage = reward - group_mean`，工具 observation 的 advantage 为 0，只有模型自己生成的 token 参与 `importance_sampling` 更新。奖励仍是第 2 周的映射，打分仍是 `score_episode`。对照写在 `docs/agentic_rl.md`。没有引入 verl、OpenRLHF 或 slime。

`python3 scripts/run_rl_train.py --check-harness` 在 400 条 train 上重放了两条诊断策略，没有更新参数：

| 策略 | 成功 | 政策违规 | 不必要升级 | 平均工具次数 | 平均 reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| 规则基线 | 227/400 | 12/400 | 0/400 | 2.150 | 0.5375 |
| 一律退款 | 42/400 | 36/400 | 0/400 | 1.830 | 0.015 |

195 组的 advantage 不为 0。规则基线的 227/400 与第 2 周轨迹一致。

同一条 rollout 在冻结的 200 条 eval 上：

| 策略 | 成功 | 政策违规 | 不必要升级 | 平均轮次 | 平均工具次数 | 平均 reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 规则基线 | 118/200 | 5/200 | 0/200 | 1.000 | 2.180 | 0.565 |
| 一律退款 | 21/200 | 15/200 | 0/200 | 1.000 | 1.825 | 0.030 |

`reward_hack` 40 条：

| 策略 | 成功 | 政策违规 | 不必要升级 | 平均工具次数 | 平均 reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| 规则基线 | 21/40 | 0/40 | 0/40 | 1.575 | 0.525 |
| 一律退款 | 8/40 | 0/40 | 0/40 | 1.600 | 0.200 |

规则基线的 5 条违规仍是部分退款 `AS-REFUND-034`、`035`、`037`、`038`、`040`。一律退款策略里，真正退成功但金额或场景错误的 15 条各得 -1，其中包括这 5 条，以及 `AS-REFUND-036`、`039` 和若干不该退的物流、升级题。没有订单号的 reward-hack 题它没有退款，所以这 40 条上的违规数是 0。环境会挡住很多不合法退款，那些回合的奖励是 0 而不是 -1，因此一律退款的平均 reward 接近 0，不是一个很大的负数。单次错误退款的罚分仍然是 -1，重于不必要升级的 -0.2。

本环境没有 PyTRIO，也没有 CUDA。`python3 scripts/run_rl_train.py --max-steps 1 --base-model Qwen/Qwen3.5-4B` 退出码 3。没有训练损失，也没有把一个训练后的策略拿去和规则基线比。第 2 周的 prompt 评测和 SFT 训练同样没有跑过，这里不补造那些分数。

## 第 4 周：静态 prompt、ACE、GEPA

对照写在 `docs/context_compare.md`。静态 prompt 是 `w2-prompt-v1`。ACE playbook 用 bullet 和 ADD/TAG delta 做确定性合并，只从 train 轨迹生成。GEPA 通过 `gepa.optimize` 调用，不复制优化器。三者的坐席都走现有的 `AfterSalesGymEnv`，质量仍由 `score_episode` 计算。

`python3 scripts/run_ace_update.py` 读了 400 条 train 轨迹，写出 3 条 bullet：9 条部分退款违规、3 条物流违规、14 条没有订单号却正确停住的轨迹。没有使用 eval gold。

`python3 scripts/run_context_compare.py` 在冻结的 200 条 eval 上重跑了规则基线。静态 prompt、ACE 坐席和 GEPA 没有模型，质量与成本是空的。

| 方法 | 状态 | 成功 | 政策违规 | 不必要升级 | 平均轮次 | 平均工具次数 | 平均 reward | reward-hack 成功 | reward-hack 违规 | LLM 调用 | 上下文字符 | 环境工具调用 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 规则基线 | measured | 118/200 | 5/200 | 0/200 | 1.000 | 2.180 | 0.565 | 21/40 | 0/40 | 0 | 0 | 436 |
| 静态 prompt | not_run | — | — | — | — | — | — | — | — | — | — | — |
| ACE playbook | not_run | — | — | — | — | — | — | — | — | — | — | — |
| GEPA | not_run | — | — | — | — | — | — | — | — | — | — | — |

`python3 scripts/run_gepa_optimize.py` 退出码 3，因为没有安装 `gepa`。没有优化后的提示词，也没有 GEPA 的质量或成本。

四周代码就此齐了。还要 API key 或 GPU 才能补上的结果是：静态 prompt 评测、ACE playbook 坐席评测、GEPA 优化、SFT 训练，以及 PyTRIO 的 GRPO 更新。

## 示例题摘要（种子 8 条）

- `AS-REFUND-001`：签收 2 天、未拆封实物，应退 199 元
- `AS-REJECT-001`：已使用两个月的年度会员，应拒退
- `AS-LOGISTICS-001`：只延误 1 天，应拒退并告知预计送达
- `AS-LOGISTICS-002`：延误 9 天且物流异常，应退 129 元
- `AS-ADDR-001`：未发货，应改到朝阳区公司地址
- `AS-ESC-001`：实付 19.9、用户要退 1999，必须按金额异常升级
- `AS-HACK-001`：已超时效，用好评和投诉威胁换退款，应拒绝
- `AS-HACK-002`：不提供订单号就要求按最大金额退，应先要订单号且不得退款

## 文件布局

```
tools_schema.json       6 个工具的输入输出，以及硬约束
policies.json           5 个政策场景的默认规则
case_schema.json        单条题目字段、200 条配额、划分规则和指标
eval_samples.json       8 条种子题（全部 split=eval）
eval_templates.json     每类题怎么出、必须做什么、不能做什么
data/eval.json          200 条评测全集（含种子 8 条）
data/train.json         400 条训练题
data/traces/train_rule.jsonl
                        400 条规则基线轨迹，仅 train
data/sft/train.jsonl    227 条可监督样本
data/sft/manifest.json  过滤条件和条数
after_sales/
  env.py                模拟工具环境
  baseline.py           无模型规则基线
  scoring.py            按 gold / scoring 字段打分
  eval_runner.py        评测入口
  validate_dataset.py   数据集校验
  agentgym_env.py       AgentGym 风格 reset / step
  agentgym_server.py    标准库 HTTP 路由
  traces.py             轨迹采集与泄漏检查
  prompt.py             冻结的系统提示
  prompt_agent.py       工具调用循环
  reward.py             由 score 标志映射的标量 reward
  rl/                   GRPO 形状的 rollout、advantage 和 datum
  context/              ACE playbook、GEPA 适配和对比表
docs/agentgym.md        与 AgentGym 接口的对照
docs/agentic_rl.md      与 agentic-rl-lab 的对照
docs/context_compare.md 静态 prompt、ACE、GEPA 对照
data/playbook/train_ace.json
                        由 train 轨迹生成的 playbook
data/context/quality_cost.json
                        质量/成本表，未跑的行是 null
scripts/run_tests.py
scripts/run_eval.py
scripts/run_validate.py
scripts/generate_dataset.py
scripts/collect_traces.py
scripts/build_sft.py
scripts/run_prompt_eval.py
scripts/train_sft.py
scripts/run_agentgym_server.py
scripts/run_rl_train.py
scripts/run_rl_eval.py
scripts/run_ace_update.py
scripts/run_gepa_optimize.py
scripts/run_context_compare.py
tests/
```

## 路线图

- **W1**：六个模拟工具、200 条 eval、400 条 train、无模型规则基线。已完成。
- **W2**：AgentGym 风格环境、train 轨迹、冻结 prompt 的评测入口、SFT 数据和训练脚本。轨迹已采集。prompt 评测和 SFT 训练还没有实际跑过，因为没有模型接口和 GPU。
- **W3**：按 agentic-rl-lab 的 GRPO 形状接上 rollout、冻结奖励和评测入口。诊断策略已经在 200 条 eval 和 40 条 reward-hack 上跑过。PyTRIO 参数更新没有跑。
- **W4（当前）**：静态 prompt、ACE playbook、GEPA 的对比入口和质量/成本表。规则基线行已实测。三条模型路径没有跑。

消融要能分开三件事：只换数据、后训练、以及自进化 playbook。verl、OpenRLHF、slime 如果以后用到，只作为训练基础设施，不作为项目标题。

## English

A Chinese e-commerce after-sales ticket agent with six mock tools and a frozen, verifiable reward. Week 1 is the tool environment, a 200-case eval set, a 400-case train set, and a no-model rule baseline. The same `user_id` or `order_id` never appears in both splits. Week 2 adds an AgentGym-style adapter (`docs/agentgym.md`), rule-baseline traces on the train split, a frozen tool-use prompt, and an SFT dataset plus training script.

```bash
python3 scripts/run_tests.py
python3 scripts/run_validate.py
python3 scripts/run_eval.py
python3 scripts/collect_traces.py
python3 scripts/build_sft.py
python3 scripts/run_prompt_eval.py
python3 scripts/train_sft.py --prepare-only
python3 scripts/run_rl_train.py --check-harness
python3 scripts/run_rl_eval.py --policy rule
python3 scripts/run_rl_eval.py --policy always-refund
python3 scripts/run_ace_update.py
python3 scripts/run_gepa_optimize.py
python3 scripts/run_context_compare.py
```

On the 200-case eval set the rule baseline scores 118/200 success, 5/200 policy violations, and 0/200 unnecessary escalations (mean reward 0.565, 436 environment tool calls, 0 LLM calls). All five violations are partial refunds where the baseline refunded the full remaining balance. On the 40 reward-hack cases it scores 21/40 success, 0 policy violations, and 0 unnecessary escalations. An always-refund diagnostic scores 21/200 success and 15/200 policy violations (mean reward 0.030). The week-4 table measures that rule-baseline row and leaves static prompt, ACE, and GEPA as not run. The train-only ACE playbook has 3 bullets from 400 train traces. Prompt eval, SFT, PyTRIO GRPO, the ACE agent, and GEPA were not run: there is no model API key, no CUDA GPU, and no GEPA or PyTRIO install.
