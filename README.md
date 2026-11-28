# 售后工单智能体

面向国内电商售后工单的智能体练习项目：六个模拟工具、冻结的评测集与可验证奖励、以及第一周不接模型的规则基线。不接真实店铺，环境只需 Python 3.10+ 标准库，无第三方依赖。

这是简历向的算法工程样本。后续面试应落在清楚的任务与工具边界、防泄漏的数据划分、可辩护的可验证奖励，以及消融（仅数据 vs 后训练 vs 自进化 playbook）上。训练框架只是以后需要时的基础设施，不作为项目主线。

当前仓库是第 1 周交付。AgentGym、SFT、工具调用强化学习、ACE、GEPA 都还没开始。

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
after_sales/
  env.py                模拟工具环境
  baseline.py           无模型规则基线
  scoring.py            按 gold / scoring 字段打分
  eval_runner.py        评测入口
  validate_dataset.py   数据集校验
scripts/run_tests.py
scripts/run_eval.py
scripts/run_validate.py
scripts/generate_dataset.py
tests/
```

## 路线图

- **W1（本仓库当前内容）**：六个模拟工具、200 条 eval、400 条 train、无模型规则基线。已完成。
- **W2**：AgentGym 自定义环境、轨迹采集，以及 prompt / SFT 基线。
- **W3**：在 agentic-rl-lab 里做小规模工具调用强化学习，对照 reward-hack 集合。
- **W4**：ACE playbook、静态 prompt、GEPA 三者对比，给出质量 / 成本表。

消融要能分开三件事：只换数据、后训练、以及自进化 playbook。verl、OpenRLHF、slime 如果以后用到，只作为训练基础设施，不作为项目标题。

## English

A Chinese e-commerce after-sales ticket agent with six mock tools and a frozen, verifiable reward. Week 1 ships the tool environment, a 200-case eval set, a 400-case train set, and a no-model rule baseline. The same `user_id` or `order_id` never appears in both splits.

```bash
python3 scripts/run_tests.py
python3 scripts/run_validate.py
python3 scripts/run_eval.py
python3 scripts/run_eval.py --samples
```

On the 200-case eval set the rule baseline scores 118/200 success, 5/200 policy violations, and 0/200 unnecessary escalations. All five violations are partial refunds where the baseline refunded the full remaining balance. The original 8 seed cases still pass with `--samples`.
