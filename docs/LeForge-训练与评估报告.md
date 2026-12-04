# LeForge 训练与评估报告

数据目录：`C:\Users\24853\.cache\huggingface\lerobot\outputs\train`

## 1. 训练任务

| 任务 | 策略 | 机器 | 步数 | batch | 最终 loss | 时长 | 状态 |
|---|---|---|---|---|---|---|---|
| local act continue +5k nw0 | act | local | 5000/5000 | 4 | 0.246 | 81 min | done |
| ACT 本地验证 10000 步 | act | local | 0/10000 | 4 | — | 1 min | done |
| local act continue 15k nw0 | act | local | 513/15000 | 4 | 0.313 | 2692 min | interrupted |
| local act continue 15k | act | local | 0/15000 | 4 | — | 1 min | failed |
| local act continue 20k amp | act | local | 0/20000 | 4 | — | 1 min | failed |
| cloud act b32 amp gpu-aug | act | ssh | 10000/10000 | 32 | 0.186 | 60 min | done |
| SmolVLA finetune b16 gpu-aug | smolvla | ssh | 0/10000 | 16 | — | 1 min | failed |
| cloud smolvla_base finetune b32 | smolvla | ssh | 0/10000 | 32 | — | 0 min | failed |
| cloud smolvla formal | smolvla | ssh | 10000/10000 | 8 | 0.130 | 32 min | done |
| local act formal | act | local | 10000/10000 | 4 | 0.333 | 63 min | done |
| cloud smoke | act | ssh | 1000/1000 | 8 | 2.086 | 4 min | done |
| ACT 本地验证 10000 步 | act | local | 10000/10000 | 4 | 0.332 | 53 min | done |
| ACT · zgx0920/common_1115_1 | act | local | 1000/1000 | 4 | 2.270 | 9 min | done |

## 2. 普通评估（离线开环）

| 模型 | avg_loss | 动作 MAE | 相对朴素基线 | 视觉敏感性 | 语言敏感性 |
|---|---|---|---|---|---|
| ACT · zgx0920/common_1115_1 | 0.481 | 12.22° | 0.617 | 0.84 | 0.00 |
| cloud act b32 amp gpu-aug | 0.190 | 4.52° | 0.238 | 0.76 | 0.00 |
| local act continue +5k nw0 | 0.226 | 5.82° | 0.291 | 0.85 | 0.00 |
| local act formal | 0.238 | 5.95° | 0.301 | 0.94 | 0.00 |
| cloud smolvla formal | 0.145 | 5.66° | 0.262 | 0.33 | 0.19 |

## 3. 仿真评估（MuJoCo 闭环）

| 模型 | 成功率 | 95% CI | 成功/总集数 | 最大抬升 | 夹爪-球最小距离 |
|---|---|---|---|---|---|
| cloud act b32 amp gpu-aug | 0% | 0.0%–27.8% | 0/10 | 0.0 cm | 9.9 cm |
| local act continue +5k nw0 | 47% | 30.2%–63.9% | 14/30 | 33.6 cm | 0.0 cm |
| local act formal | 27% | 14.2%–44.4% | 8/30 | 2.4 cm | 1.5 cm |
| cloud smolvla formal | 0% | 0.0%–27.8% | 0/10 | 0.0 cm | 10.7 cm |

> 样本量只有 10 集，区间很宽；比较模型时应看区间是否重叠，而不是只看点估计。

## 4. 结论

- **开环误差最低的模型，闭环成功率反而更低** — cloud act b32 amp gpu-aug 的离线动作误差最低（4.52°），但仿真只成功 0/10；local act continue +5k nw0 的误差是 5.82°，却成功 14/30。说明离线 MAE 只反映“像不像示教轨迹”，不反映“能不能闭环追目标”，评估必须两种都做。
- **成功率差异的置信区间重叠，暂不足以下结论** — local act continue +5k nw0 为 47%（95% CI 30%–64%），local act formal 为 27%（95% CI 14%–44%）。30 集样本下这个差距不显著；要区分两者，应加大集数或改用 variants=train/holdout 跑多场景。
- **4 个任务失败，最常见的是 cuda_oom（2 次）** — 失败任务都已给出证据行和修法，展开即可看到命中的原始日志。

## 5. 失败归因

- **local act continue 15k**：显存不足
  - 证据：`RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)``
  - 修法：把 batch_size 减半、num_workers 降下来，或换 24GB 以上的卡；不要靠加大 batch 换速度。
- **local act continue 20k amp**：显存不足
  - 证据：`torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total capacity of 7.96 GiB of which 5.48 GiB is free. Of the allocated memory 1.31 GiB is allocated by PyTorch, and 47.20 MiB is reserved by PyTorch but unallocated. If reserved but unallocated m`
  - 修法：把 batch_size 减半、num_workers 降下来，或换 24GB 以上的卡；不要靠加大 batch 换速度。
- **SmolVLA finetune b16 gpu-aug**：从 checkpoint 微调时没关掉 Hub 推送
  - 证据：`ValueError: 'repo_id' argument missing. Please specify it to push the model to the hub.`
  - 修法：启动命令显式带上 --policy.push_to_hub=false（LeForge 已在 train.py 补上），或填写目标 Hub 仓库 id。
- **cloud smolvla_base finetune b32**：从 checkpoint 微调时没关掉 Hub 推送
  - 证据：`ValueError: 'repo_id' argument missing. Please specify it to push the model to the hub.`
  - 修法：启动命令显式带上 --policy.push_to_hub=false（LeForge 已在 train.py 补上），或填写目标 Hub 仓库 id。
