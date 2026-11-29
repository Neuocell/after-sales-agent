# 第 4 周：静态 prompt、ACE playbook、GEPA

三件事比的是上下文，不是再换一套打分。质量仍然来自 `score_episode`。成本只记模型调用次数、发给模型的上下文字符数，以及环境工具次数。规则基线没有模型调用，所以它的 LLM 成本是 0，只作为非模型参照。

| 方法 | 怎么接到这个环境 | 用什么数据更新 |
| --- | --- | --- |
| 静态 prompt | 第 2 周 `w2-prompt-v1`，`prompt_agent.run_episode` 走 `AfterSalesGymEnv` | 不更新 |
| ACE playbook | `after_sales/context/playbook.py` 按 ACE 的 bullet 和 delta（ADD / UPDATE / TAG / REMOVE）做确定性合并。渲染后的 playbook 加在系统提示后面，再走同一个工具循环 | 只读 train 轨迹。不读 eval gold，拒绝 eval 的 `user_id` / `order_id` |
| GEPA | 安装 `gepa` 之后调用 `gepa.optimize`。种子是冻结的 system prompt。trainset 只有 `user_id` 和 `user_message`。不把 eval 集放进 `valset` | 只在 train 上优化。没有库或 API key 时不启动 |

没有模型时，静态 prompt、带 playbook 的坐席、以及 GEPA 的质量和成本都是 `not_run`，表里是空的，不填 0。可以离线做的是：用 train 轨迹更新 playbook，以及在冻结 eval 上重跑规则基线。

```bash
python3 scripts/run_ace_update.py
python3 scripts/run_gepa_optimize.py
python3 scripts/run_context_compare.py
```

`run_gepa_optimize.py` 在缺少 `gepa` 或模型密钥时退出码为 3。
