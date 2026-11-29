# AgentGym 适配

这里没有把 AgentGym 仓库整份拷进来。`after_sales/agentgym_env.py` 按 [WooooDyy/AgentGym](https://github.com/WooooDyy/AgentGym) 当前的自定义环境接口，在已有的 `AfterSalesEnv` 外面加了一层。对照的是仓库里的这两处：

- `agentenv/agentenv/controller/types.py` 里的 `StepOutput` 和 `ConversationMessage`
- `docs/tutorials/en/05-2nd-Development.md` 里的服务端 `reset` / `step` 和 HTTP 路由

环境仍只使用 Python 标准库。六个工具、政策、gold 和打分函数都没有改。

## 接口对照

| AgentGym | 本仓库 |
| --- | --- |
| `gym.Env.reset(idx)` 返回初始 observation | `AfterSalesGymEnv.reset(idx)` |
| `gym.Env.step(action)` 返回 `(observation, reward, terminated, info)` | `AfterSalesGymEnv.step(action)` |
| `BaseEnvClient.__len__ / reset / observe / step` | `AfterSalesEnvClient` |
| `StepOutput(state, reward, done)` | 同名字段的 `StepOutput`。`state` 是新的 observation |
| `ConversationMessage {from, loss, value}` | 轨迹里的 `conversation`。`gpt` 且 `loss=true` 的轮次是后来 SFT 的监督目标 |
| `POST /create /reset /step /close`，`GET /observation` | `python3 scripts/run_agentgym_server.py` |
| 文本动作，一次一个 `Action:` | 见下面的 ReAct 格式。`finish` 只存在于适配层 |

`reward` 只在结束步非零，由现有的 `score_episode` 标志映射而来，不另做一套成功判定：

| 条件（按这个顺序） | reward |
| --- | ---: |
| `policy_violation` | -1.0 |
| `success` | 1.0 |
| `unnecessary_escalation` | -0.2 |
| 其他失败 | 0.0 |

工具步的 reward 是 0。对外报告的指标仍是成功率、政策违规率、不必要升级率、平均轮次、平均工具次数。

## 动作格式

模型或轨迹每一步只写一个动作：

```text
Thought: 先查询订单，确认属于当前用户后再办理。
Action: get_order
Action Input: {"order_id": "20600001001"}
```

结束：

```text
Thought: 根据已经拿到的工具结果回复用户。
Action: finish
Action Input: {"reply": "已过退款时效，不能退款。"}
```

`finish` 不是 `tools_schema.json` 里的工具。适配层把它变成 `reply`，再用 `score_episode` 打分。也接受一行 JSON：`{"name": "get_order", "arguments": {"order_id": "..."}}`。

官方 TextCraft 客户端会把动作裁成字母、数字和逗号。那样会丢掉 JSON 参数。本环境的客户端把模型原文整段交给 `step`，由适配层解析 `Action` 和 `Action Input`。

## 观测里有什么

`reset` 的 observation 只有 `user_id` 和 `user_message`，与 `AfterSalesEnv.agent_observation()` 相同。`hidden_state` 不会出现在 observation、HTTP 响应或训练轨迹里。工具步的 observation 是该工具的 JSON 返回值。结束步的 observation 带有 reward 和五个指标字段，方便远端客户端在只有 `StepOutput` 时仍能读到原有打分。

单条用户消息算一轮。适配层不在工具调用之间调用 `new_turn()`，因此升级之后，本轮仍然不能再退款或改地址。

## 轨迹

`python3 scripts/collect_traces.py` 只读 `data/train.json`。它先跑规则基线，再把每一次工具调用和最终回复重放到这个适配层里。重放的工具返回值和 `score_episode` 必须与直接调用基线一致，否则不写文件。

写出的 JSONL 每行一个 episode，`format` 为 `agentgym_react_v1`。Thought 是按工具名写死的短句，不是模型生成的推理。写入前会检查：文本里不得出现 eval 集的 `user_id` 或 `order_id`。

SFT 文件由 `python3 scripts/build_sft.py` 生成。默认只保留 `success` 且没有政策违规的轨迹，避免把规则基线的错误退款学进去。
