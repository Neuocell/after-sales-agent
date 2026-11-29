# 第 3 周：工具调用强化学习

训练载体是 [Datawhale agentic-rl-lab](https://github.com/datawhalechina/agentic-rl-lab) 的实验形状，不是把那个仓库拷进来，也不是 verl、OpenRLHF 或 slime。环境和打分仍然是本仓库已经冻结的部分。

对照的是 lab 里 Search-R1 / ALFWorld 这一路：

| agentic-rl-lab | 本仓库 |
| --- | --- |
| `protocol.py`：声明工具、解析一次 `<tool_call>` | `after_sales/rl/protocol.py`。六个工具来自 `tools_schema.json`，另加适配层的 `finish` |
| `rollout.py`：多轮采样，工具结果写回上下文 | `after_sales/rl/rollout.py`，每一步调用已有的 `AfterSalesGymEnv.step` |
| 结果奖励，而不是给“调用了工具”加分 | `episode_reward(score_episode(...))`。映射不变：政策违规 -1，成功 1，不必要升级 -0.2，其他失败 0 |
| 同题组内 `advantage = reward - group_mean` | `after_sales/rl/advantage.py`。不除标准差，没有价值网络 |
| observation token 的 advantage 为 0，只有 assistant token 带组内 advantage | `after_sales/rl/datum.py`，右移后长度与 lab 的 `build_datum` 一致 |
| `training_client.forward_backward(..., loss_fn="importance_sampling")` 然后 `optim_step` | `scripts/run_rl_train.py` 在安装了 PyTRIO 且能连上服务时才走这条路径 |

模型每轮只产生一个动作。`<tool_call>{"name","arguments"}</tool_call>` 会转成第 2 周已经支持的 ReAct 文本，再交给环境。observation 仍然只有 `user_id`、`user_message` 和工具返回值。`hidden_state` 不进入提示，也不进入轨迹文本。

训练数据只读 `data/train.json`。写入或检查轨迹之前会拒绝 eval 的 `user_id` 和 `order_id`。一组轨迹的奖励如果完全相同，advantage 全是 0，参数更新会跳过。这是 GRPO 的正常结果，不是训练损失。

`AlwaysRefundPolicy` 用来检查奖励：查到订单后按剩余金额全额退。环境自己会挡住不符合工具检查的退款；一旦错误退款真正成功，`score_episode` 把它记为政策违规，奖励是 -1。漏升级和不必要升级仍然轻于这个罚分。

PyTRIO 没有安装、或者服务连不上时，训练命令退出码是 3，不写损失，也不编造和规则基线的对比。`--check-harness` 只在 train 上重放规则基线和一律退款策略，用来确认 rollout 和 advantage，它不是训练出来的策略。

```bash
python3 scripts/run_rl_train.py --check-harness
python3 scripts/run_rl_eval.py --policy rule
python3 scripts/run_rl_eval.py --policy always-refund
python3 scripts/run_rl_train.py --max-steps 20 --group-size 4 --base-model Qwen/Qwen3.5-4B
```

最后一条需要 PyTRIO。评测 200 条和其中 40 条 `reward_hack` 用的是同一套 `score_episode` 指标：成功率、政策违规率、不必要升级率、平均轮次、平均工具次数，另外打印平均 reward。
