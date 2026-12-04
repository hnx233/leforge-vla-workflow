# LeForge Run Inspector

LeForge 训练/评估任务的失败归因与横向对比看板。只读 LeForge 的落盘记录，不改代码、不占 GPU。

- 8 类失败模式自动归因（附命中的原始日志行与修法）
- 开环动作误差 vs 闭环仿真成功率对比（散点 + 自动结论）
- 任务表可排序、可下钻，能看到实际执行的训练命令
- 一键导出 Markdown 评估报告

## 运行

```powershell
cd C:\Users\24853\LeForge\run-inspector
C:\Users\24853\LeForge\lerobot-env\Scripts\python.exe server.py
```

打开 <http://127.0.0.1:8010>。

环境变量：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `LEFORGE_DATA_DIR` | `%USERPROFILE%\.cache\huggingface\lerobot\outputs\train` | 任务记录目录（LeForge 的 outputs/train） |
| `PORT` | `8010` | 监听端口 |

## 数据从哪来

每个任务一个目录，内含：

- `job.json` — 配置、状态、指标、`validation_results`、`sim_eval_results`
- `log.jsonl` — 逐行 `{timestamp, message}`，含 SSH 训练命令与 traceback

## 接口

| 路由 | 说明 |
|---|---|
| `GET /` | 看板页面 |
| `GET /api/overview` | 聚合指标 + 结论 + 全部任务 + 合并后的模型 |
| `GET /api/runs` | 任务原始列表 |
| `GET /api/runs/{id}` | 单个任务详情 |
| `GET /api/models` | 按模型合并后的指标（训练记录 + 导入副本） |
| `GET /api/report.md` | 导出 Markdown 报告 |

## 目录

```
run-inspector/
├── server.py          # FastAPI：扫描 job.json/log.jsonl、归因、聚合、出报告
├── static/index.html  # 页面骨架
├── static/app.js      # 渲染：KPI / 结论 / 散点 / 表格 / 下钻
├── static/style.css   # 深色主题
└── 产品介绍.md         # 设计说明（面向考核交付）
```
