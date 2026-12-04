# LeForge VLA 开发与评测工作流（Run Inspector + 3D MuJoCo 闭环验证 + 2D/2.5D 沙箱）

本仓库沉淀了基于 **LeForge / LeRobot (SO-101)** 的真实 3D VLA 训练、评测与诊断全流程成果，包含：

1. **LeForge Run Inspector (`run-inspector/`)**：面向真实 LeForge 3D 训练/仿真工作流的分析、诊断与报告面板（独立无侵入式扩展）。
2. **3D MuJoCo 闭环评测数据与演示视频 (`eval_data/`, `demo_videos/`)**：本地 RTX 5060 8GB 安全续训（10k → 15k 步 ACT）的 30 局 3D MuJoCo 抓取评测结果与三视角回放视频。
3. **VLA Studio 2D (`vla_studio_2d/`)**：LeForge 之前的高频算法迭代沙箱（2D/2.5D 方块叠放、29 维全局 Token、角度标定与分层成功率诊断）。
4. **完整交付文档 (`docs/`)**：中英文结构化 Word / Markdown 技术报告与产品说明。

---

## 核心实验结果（3D MuJoCo 闭环评测）

| 运行名称 | 步数 | 离线 MAE | 3D 闭环成功率 | 95% Wilson CI | 最高抬升 | 最小夹爪-目标距 |
|---|---:|---:|---:|---:|---:|---:|
| `cloud act b32 amp gpu-aug`（开环误导反例） | 50k | **4.52°** | 0.0% (0/10) | 0.0% – 27.8% | — | — |
| `local act formal`（10k 基线） | 10k | 6.21° | 26.7% (8/30) | 14.2% – 44.4% | — | — |
| **`local act continue +5k nw0`（15k 续训）** | **15k** | **5.82°** | **46.7% (14/30)** | **30.2% – 63.9%** | **33.6 cm** | **0.05 cm** |

> 结论：仅看离线开环误差（MAE / Loss）会严重误判真实抓取表现；通过 Run Inspector 引入 **30 局闭环评测 + 95% Wilson 置信区间 + 失败自动归因**，结合 RTX 5060 8GB 显存安全续训配置（`batch_size=4, num_workers=0, policy_use_amp=false, policy_push_to_hub=false`），闭环抓取成功率从 `26.7%` 提升至 **`46.7%`**。

---

## 演示视频与界面预览

### 1. 3D MuJoCo 三视角抓取回放（15k ACT 模型）
目录 [`demo_videos/3d_mujoco_act_15k/`](./demo_videos/3d_mujoco_act_15k/) 包含 10 条三视角拼接（顶视 / 侧视 / 腕部相机）MP4 评测回放视频：
- 推荐先看：[`eval_episode_3.mp4`](./demo_videos/3d_mujoco_act_15k/eval_episode_3.mp4)、[`eval_episode_4.mp4`](./demo_videos/3d_mujoco_act_15k/eval_episode_4.mp4)、[`eval_episode_7.mp4`](./demo_videos/3d_mujoco_act_15k/eval_episode_7.mp4)
- 10k 基线对比视频位于：[`demo_videos/3d_mujoco_act_10k_baseline/`](./demo_videos/3d_mujoco_act_10k_baseline/)

![LeForge 3D MuJoCo 回放网格](./demo_videos/screenshots/leforge_3d_mujoco_playback.png)

### 2. LeForge Run Inspector 分析面板
![LeForge Run Inspector](./demo_videos/screenshots/inspector_dashboard.png)

### 3. VLA Studio 2D/2.5D 算法验证沙箱
![VLA Studio 2D](./demo_videos/screenshots/vla_studio_2d_demo.png)

---

## 目录结构

```text
.
├── run-inspector/                  # LeForge Run Inspector 后端与前端源码
├── vla_studio_2d/                  # 2D/2.5D VLA 算法快速验证沙箱（含权重与数据集）
├── demo_videos/
│   ├── 3d_mujoco_act_15k/          # 15k 步 ACT 模型 3D MuJoCo 三视角回放 (10 条 MP4)
│   ├── 3d_mujoco_act_10k_baseline/ # 10k 步基线对比回放 (5 条 MP4)
│   └── screenshots/                # 关键演示界面截图
├── eval_data/
│   ├── act_15k_continue/           # 15k 步 30 局评测 JSON 与诊断数据
│   ├── act_10k_baseline/           # 10k 步 30 局评测 JSON 与诊断数据
│   └── inspector_runs_snapshot.json# 16 次完整训练/失败运行的聚合快照
└── docs/
    ├── LeForge-VLA流程优化-完整交付说明.docx
    ├── LeForge-VLA流程优化-完整交付说明.md
    ├── LeForge-训练与评估报告.md
    └── LeForge-Run-Inspector-产品介绍.docx
```

---

## 快速启动

### 启动 LeForge Run Inspector
```bash
python run-inspector/server.py --port 8010
# 浏览器打开 http://127.0.0.1:8010
```

### 启动 VLA Studio 2D/2.5D 沙箱
```bash
python vla_studio_2d/serve.py
# 浏览器打开 http://127.0.0.1:18766
```
