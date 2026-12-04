"""LeForge Run Inspector — 训练/评估任务的失败归因与横向对比看板。

读 LeForge 自己写下的任务记录（每个任务一个目录，内含 job.json + log.jsonl），
不做任何写操作，也不占用 GPU：
  - job.json   任务的配置、状态、指标、普通评估/仿真评估结果
  - log.jsonl  逐行 {timestamp, message}，失败原因都在这里

启动：python server.py  →  http://127.0.0.1:8010
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

DATA_DIR = Path(
    os.environ.get("LEFORGE_DATA_DIR")
    or (Path.home() / ".cache" / "huggingface" / "lerobot" / "outputs" / "train")
)
STATIC_DIR = Path(__file__).resolve().parent / "static"

# 失败任务的日志经常几百 KB，只读尾部足够定位原因，也避免把大日志整个拉进内存。
LOG_TAIL_BYTES = 400_000

# ── 失败归因规则库 ────────────────────────────────────────────────────────────
# 每条规则 = 日志特征 + 人话原因 + 可执行的修法。顺序即优先级：越靠前的越具体，
# 例如 "repo_id 缺失" 必须先于泛指 ValueError 的规则命中。
RULES: list[dict] = [
    {
        "code": "hub_push_without_repo",
        "severity": "blocking",
        "pattern": r"repo_id'? argument missing",
        "title": "从 checkpoint 微调时没关掉 Hub 推送",
        "detail": (
            "lerobot 的策略配置自带 push_to_hub（SmolVLA 基础模型为 True），"
            "从 --policy.path 微调时该字段随 checkpoint 的 config.json 一起载入，"
            "训练前校验要求同时给出 --policy.repo_id，于是直接退出。"
        ),
        "fix": "启动命令显式带上 --policy.push_to_hub=false（LeForge 已在 train.py 补上），或填写目标 Hub 仓库 id。",
    },
    {
        "code": "cuda_oom",
        "severity": "blocking",
        "pattern": r"(CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED)",
        "title": "显存不足",
        "detail": "当前 batch size × 分辨率 × 相机数超过了卡上可用显存。",
        "fix": "把 batch_size 减半、num_workers 降下来，或换 24GB 以上的卡；不要靠加大 batch 换速度。",
    },
    {
        "code": "host_oom",
        "severity": "blocking",
        "pattern": r"(^|\s)Killed(\s|$)|exit code 137",
        "title": "宿主内存被打满（被 OOM Killer 杀掉）",
        "detail": "dataloader 的 worker 数 × 视频解码缓冲吃满内存，进程被内核直接杀死，日志里没有 Python 异常。",
        "fix": "减小 num_workers（8 核机器给 2–4），或改用 torchcodec/pyav 的流式解码。",
    },
    {
        "code": "network_blocked",
        "severity": "blocking",
        "pattern": r"(502 Bad Gateway|Connection reset by peer|Temporary failure in name resolution|Read timed out|ProxyError)",
        "title": "集群代理/网络不通",
        "detail": "pod 的 HTTP 代理对某些域名返回 502 或直接重置连接，apt / pip / HF 下载会卡住或失败。",
        "fix": "给 apt/pip 单独绕开代理（env -u http_proxy -u https_proxy …），或换 HF_ENDPOINT 国内镜像。",
    },
    {
        "code": "ssh_unstable",
        "severity": "blocking",
        "pattern": r"(Error reading SSH protocol banner|Socket is closed|SSHException|No existing session)",
        "title": "SSH 长连接被断开",
        "detail": "云端 Pod 的 SSH 走 TCP 代理，长时间训练日志流会被中途掐断，LeForge 随即把任务判定为失败。",
        "fix": "远端用 nohup/setsid 把训练放到后台写日志，本地轮询日志而不是死守一条连接。",
    },
    {
        "code": "ffmpeg_missing",
        "severity": "blocking",
        "pattern": r"ffmpeg is unavailable|ffmpeg: command not found",
        "title": "缺少 ffmpeg",
        "detail": "torchcodec 解码视频数据集依赖 ffmpeg，缺了会在训练中途炸。",
        "fix": "apt-get install -y ffmpeg（先换国内源），或改用 --dataset.video_backend=pyav。",
    },
    {
        "code": "torchcodec_abi",
        "severity": "warning",
        "pattern": r"(torchcodec|libavcodec).*(undefined symbol|version)",
        "title": "torchcodec 与 torch ABI 不匹配",
        "detail": "torchcodec 按 torch 小版本发布但元数据不钉 ABI，装到不匹配的版本会导入失败。",
        "fix": "按 torch 小版本逐个回退 torchcodec==0.x，或临时用 pyav 后端。",
    },
    {
        "code": "dataset_missing",
        "severity": "blocking",
        "pattern": r"(DatasetNotFoundError|No such file or directory.*(dataset|\.parquet|meta/info\.json))",
        "title": "数据集路径/下载失败",
        "detail": "数据集没有本地缓存且 Hub 拉取失败，或 meta/info.json 缺失导致 schema 推断失败。",
        "fix": "先在本地或 pod 上 hf download 拉一次数据集，再用 dataset_root 指向本地目录。",
    },
]

_COMPILED = [(r, re.compile(r["pattern"], re.IGNORECASE | re.MULTILINE)) for r in RULES]


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _tail_lines(path: Path) -> list[str]:
    """读日志尾部并转成纯文本行；log.jsonl 每行是 {timestamp, message}。"""
    if not path.is_file():
        return []
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - LOG_TAIL_BYTES))
            raw = fh.read().decode("utf-8", errors="replace")
    except Exception:
        return []
    lines: list[str] = []
    for raw_line in raw.splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        if raw_line.startswith("{"):
            try:
                lines.append(str(json.loads(raw_line).get("message", "")))
                continue
            except Exception:
                pass
        lines.append(raw_line)
    return lines


def _match_rule(lines: list[str]) -> dict | None:
    for raw_rule, pattern in _COMPILED:
        for line in reversed(lines):  # 从最近的日志往回找，命中最新一次故障
            if pattern.search(line):
                return {
                    "code": raw_rule["code"],
                    "severity": raw_rule["severity"],
                    "title": raw_rule["title"],
                    "detail": raw_rule["detail"],
                    "fix": raw_rule["fix"],
                    "evidence": line.strip()[:280],
                }
    return None


_SSH_CMD = re.compile(r"^SSH command:\s*(.+)$")


def _command_facts(lines: list[str]) -> dict:
    """把实际执行的训练命令解析成关键参数，便于解释"为什么这次会挂"。"""
    cmd = ""
    for line in lines:
        m = _SSH_CMD.search(line)
        if m:
            cmd = m.group(1)
            break
    facts: dict = {"command": cmd[:600] if cmd else "", "flags": {}}
    if not cmd:
        return facts
    for key in (
        "policy.path",
        "policy.type",
        "policy.push_to_hub",
        "policy.repo_id",
        "policy.use_amp",
        "batch_size",
        "steps",
        "num_workers",
        "dataset.repo_id",
        "dataset.image_transforms.enable",
        "dataset.video_backend",
    ):
        m = re.search(rf"--{re.escape(key)}[ =]([^\s]+)", cmd)
        if m:
            facts["flags"][key] = m.group(1).strip("'\"")
    return facts


def _num(value, default=None):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _wilson_ci(successes: int, n: int, provided=None) -> list[float] | None:
    """Wilson 95% 区间：小样本（10 集）下比正态近似可靠，也是 lerobot 的算法。"""
    if provided:
        try:
            low, high = float(provided[0]), float(provided[1])
            return [round(low, 1), round(high, 1)]
        except (TypeError, ValueError, IndexError):
            pass
    if n <= 0:
        return None
    import math

    z = 1.96
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, center - half) * 100, 1), round(min(1.0, center + half) * 100, 1)]


def _summarize(run_dir: Path, job: dict) -> dict:
    cfg = job.get("config") or {}
    metrics = job.get("metrics") or {}
    validation = job.get("validation_results") or {}
    sim = job.get("sim_eval_results") or {}

    started = _num(job.get("started_at"))
    ended = _num(job.get("ended_at")) or (time.time() if job.get("state") == "running" else None)
    duration_s = (ended - started) if (started and ended and ended > started) else None
    step = int(_num(metrics.get("current_step"), 0) or 0)

    sim_overall = sim.get("overall") or {}
    env_metrics = sim_overall.get("env_metrics") or {}
    probe = validation.get("probe") or {}
    per_joint = validation.get("per_joint_mae_deg") or []

    return {
        "id": job.get("id") or run_dir.name,
        "name": job.get("name") or job.get("id") or run_dir.name,
        "state": job.get("state") or "unknown",
        "runner": job.get("runner") or "local",
        # imported = 从别处拷回来的权重副本（导出/导入），没有训练过程，
        # 统计“训练任务”时不能算进去，否则步数和时长全是 0，看着像失败。
        "kind": "imported" if (job.get("runner") or "local") == "imported" else "train",
        "policy": cfg.get("policy_type") or "?",
        "dataset": cfg.get("dataset_repo_id") or "",
        "steps": int(_num(cfg.get("steps"), 0) or 0),
        "batch_size": int(_num(cfg.get("batch_size"), 0) or 0),
        "num_workers": int(_num(cfg.get("num_workers"), 0) or 0),
        "use_amp": bool(cfg.get("policy_use_amp")),
        "augmentation": bool(cfg.get("augmentation_enable")),
        "pretrained": cfg.get("policy_pretrained_path") or "",
        "seed": int(_num(cfg.get("seed"), 0) or 0),
        "started_at": started,
        "ended_at": job.get("ended_at"),
        "duration_min": round(duration_s / 60, 1) if duration_s else None,
        "current_step": step,
        "final_loss": _num(metrics.get("current_loss")),
        "checkpoint_count": int(_num(job.get("checkpoint_count"), 0) or 0),
        "throughput": round(step / duration_s, 2) if (duration_s and step) else None,
        "error_message": job.get("error_message") or "",
        "exit_code": job.get("exit_code"),
        "validation": {
            "state": job.get("validation_state") or "none",
            "avg_loss": _num(validation.get("avg_loss")),
            "action_mae": _num(validation.get("action_mae")),
            "mae_vs_naive": _num(validation.get("mean_mae_vs_naive")),
            "num_samples": int(_num(validation.get("num_samples"), 0) or 0),
            "per_joint_mae": [_num(x) for x in per_joint] if per_joint else [],
            "vision_sensitivity": _num(probe.get("vision_sensitivity")),
            "language_sensitivity": _num(probe.get("language_sensitivity")),
            "shift_sign_agreement": _num(probe.get("shift_sign_agreement")),
        },
        "sim": {
            "state": job.get("sim_eval_state") or "none",
            "success_rate": _num(sim_overall.get("pc_success")),
            "n_success": int(_num(sim_overall.get("n_success"), 0) or 0),
            "n_episodes": int(_num(sim_overall.get("n_episodes"), 0) or 0),
            # lerobot 会给 Wilson 区间；缺了就自己算，避免"20% vs 0%"被当成确定性差异。
            "success_ci95": _wilson_ci(
                int(_num(sim_overall.get("n_success"), 0) or 0),
                int(_num(sim_overall.get("n_episodes"), 0) or 0),
                sim_overall.get("pc_success_ci95"),
            ),
            "max_lift_m": _num(env_metrics.get("max_lift_m")),
            "min_gripper_ball_m": _num(env_metrics.get("gripper_ball_min_distance_m")),
            "contact_steps": _num(env_metrics.get("gripper_ball_contact_steps")),
            "grasp": sim.get("grasp_summary") or {},
        },
        "run_dir": str(run_dir),
    }


def load_runs() -> list[dict]:
    runs: list[dict] = []
    if not DATA_DIR.is_dir():
        return runs
    for run_dir in DATA_DIR.iterdir():
        if not run_dir.is_dir():
            continue
        job = _read_json(run_dir / "job.json")
        if not job:
            continue
        row = _summarize(run_dir, job)
        lines = _tail_lines(run_dir / "log.jsonl")
        row["diagnosis"] = _match_rule(lines) if row["state"] == "failed" else None
        row["command"] = _command_facts(lines) if lines else {"command": "", "flags": {}}
        runs.append(row)
    runs.sort(key=lambda r: r.get("started_at") or 0, reverse=True)
    return runs


def _base_name(name: str) -> str:
    """导出到本地的权重副本名字会带 " (step 10000)" 后缀，去掉它才能和原任务对上。"""
    return re.sub(r"\s*\(step\s*\d+\)\s*$", "", name or "").strip()


def group_models(runs: list[dict]) -> list[dict]:
    """把「训练记录」和「导出后做仿真的副本」合并成同一个模型。

    LeForge 的评估分散在两条记录上：普通评估通常跑在训练任务上，仿真评估只能跑在
    导入的权重副本上。不合并就会得出"开环误差最低的模型"挑错对象的结论。
    """
    groups: dict[tuple[str, str], list[dict]] = {}
    for run in runs:
        groups.setdefault((run["policy"], _base_name(run["name"])), []).append(run)

    models: list[dict] = []
    for (policy, base), items in groups.items():
        train = next((x for x in items if x["kind"] == "train"), None)
        anchor = train or items[0]
        val_run = next((x for x in items if x["validation"]["action_mae"] is not None), None)
        sim_run = next((x for x in items if x["sim"]["n_episodes"]), None)
        models.append({
            "key": f"{policy}::{base}",
            "name": base or anchor["name"],
            "policy": policy,
            "runner": anchor["runner"],
            "kind": anchor["kind"],
            "steps": anchor["current_step"],
            "batch_size": anchor["batch_size"],
            "final_loss": anchor["final_loss"],
            "source_run_id": anchor["id"],
            "run_ids": [x["id"] for x in items],
            "runs": len(items),
            "validation": (val_run or anchor)["validation"],
            "sim": (sim_run or anchor)["sim"],
        })
    models.sort(key=lambda m: (m["policy"], m["name"]))
    return models


def _insights(models: list[dict], runs: list[dict]) -> list[dict]:
    """把对比里值得写进报告的结论自动挑出来（有数据才说，没数据不编）。

    指标类结论按「模型」算（合并了训练记录与导入副本），失败统计按「任务」算。
    """
    out: list[dict] = []
    with_sim = [r for r in models if r["sim"]["state"] == "done" and r["sim"]["n_episodes"]]
    both = [r for r in with_sim if r["validation"]["action_mae"] is not None]

    if len(both) >= 2:
        best_open = min(both, key=lambda r: r["validation"]["action_mae"])
        best_closed = max(both, key=lambda r: (r["sim"]["success_rate"] or 0))
        if (best_open["key"] != best_closed["key"]
                and (best_open["sim"]["success_rate"] or 0) < (best_closed["sim"]["success_rate"] or 0)):
            out.append({
                "tone": "warn",
                "title": "开环误差最低的模型，闭环成功率反而更低",
                "body": (
                    f"{best_open['name']} 的离线动作误差最低（{best_open['validation']['action_mae']:.2f}°），"
                    f"但仿真只成功 {best_open['sim']['n_success']}/{best_open['sim']['n_episodes']}；"
                    f"{best_closed['name']} 的误差是 {best_closed['validation']['action_mae']:.2f}°，"
                    f"却成功 {best_closed['sim']['n_success']}/{best_closed['sim']['n_episodes']}。"
                    "说明离线 MAE 只反映“像不像示教轨迹”，不反映“能不能闭环追目标”，"
                    "评估必须两种都做。"
                ),
            })
    ok_sim = [r for r in with_sim if (r["sim"]["success_rate"] or 0) > 0]
    if with_sim and not ok_sim:
        out.append({
            "tone": "warn",
            "title": "完成仿真评估的模型全部 0 成功率",
            "body": "先看夹爪到球的最小距离：距离一直是十几厘米说明策略根本没往球去，问题在感知/域差；距离很近但抬不起来，才是抓取力与夹爪标定的问题。",
        })

    # 10 集样本的 95% 区间能覆盖到近 30 个百分点，"20% vs 0%"往往并不显著。
    # 宁可在这里泼冷水，也不要让报告把噪声写成结论。
    ci_runs = sorted(
        [r for r in with_sim if r["sim"].get("success_ci95")],
        key=lambda r: r["sim"]["success_rate"] or 0,
        reverse=True,
    )
    if len(ci_runs) >= 2:
        top, second = ci_runs[0], ci_runs[1]
        lo1, hi1 = top["sim"]["success_ci95"]
        lo2, hi2 = second["sim"]["success_ci95"]
        if lo1 <= hi2 and (top["sim"]["success_rate"] or 0) > (second["sim"]["success_rate"] or 0):
            out.append({
                "tone": "info",
                "title": "成功率差异的置信区间重叠，暂不足以下结论",
                "body": (
                    f"{top['name']} 为 {top['sim']['success_rate']:.0f}%（95% CI {lo1:.0f}%–{hi1:.0f}%），"
                    f"{second['name']} 为 {second['sim']['success_rate']:.0f}%（95% CI {lo2:.0f}%–{hi2:.0f}%）。"
                    f"{top['sim']['n_episodes']} 集样本下这个差距不显著；要区分两者，"
                    "应加大集数或改用 variants=train/holdout 跑多场景。"
                ),
            })

    failed = [r for r in runs if r["state"] == "failed"]
    if failed:
        codes: dict[str, int] = {}
        for r in failed:
            code = (r.get("diagnosis") or {}).get("code") or "unknown"
            codes[code] = codes.get(code, 0) + 1
        top = max(codes.items(), key=lambda kv: kv[1])
        out.append({
            "tone": "info",
            "title": f"{len(failed)} 个任务失败，最常见的是 {top[0]}（{top[1]} 次）",
            "body": "失败任务都已给出证据行和修法，展开即可看到命中的原始日志。",
        })
    return out


app = FastAPI(title="LeForge Run Inspector")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/runs")
def api_runs() -> dict:
    runs = load_runs()
    return {"data_dir": str(DATA_DIR), "count": len(runs), "runs": runs}


@app.get("/api/overview")
def api_overview() -> dict:
    runs = load_runs()
    models = group_models(runs)
    trained = [r for r in runs if r["kind"] == "train"]
    evaluated = [m for m in models if m["validation"]["action_mae"] is not None]
    simmed = [m for m in models if m["sim"]["n_episodes"]]
    best = min(evaluated, key=lambda m: m["validation"]["action_mae"]) if evaluated else None
    return {
        "data_dir": str(DATA_DIR),
        "runs": len(trained),
        "imported": len(runs) - len(trained),
        "failed": sum(1 for r in trained if r["state"] == "failed"),
        "running": sum(1 for r in runs if r["state"] == "running"),
        "evaluated": len(evaluated),
        "simulated": len(simmed),
        "best_open_loop": None if not best else {
            "name": best["name"],
            "mae": best["validation"]["action_mae"],
        },
        "best_success_rate": max((m["sim"]["success_rate"] or 0) for m in simmed) if simmed else None,
        "insights": _insights(models, runs),
        "models": models,
        "items": runs,
    }


@app.get("/api/models")
def api_models() -> dict:
    return {"models": group_models(load_runs())}


@app.get("/api/runs/{run_id}")
def api_run(run_id: str) -> dict:
    for run in load_runs():
        if run["id"] == run_id:
            return run
    raise HTTPException(status_code=404, detail=f"run {run_id!r} not found")


def _report_markdown(runs: list[dict]) -> str:
    models = group_models(runs)
    evaluated = [m for m in models if m["validation"]["action_mae"] is not None]
    simmed = [m for m in models if m["sim"]["n_episodes"]]
    lines = ["# LeForge 训练与评估报告", "", f"数据目录：`{DATA_DIR}`", ""]

    def fmt(value, digits=2, suffix=""):
        return "—" if value is None else f"{value:.{digits}f}{suffix}"

    lines += ["## 1. 训练任务", "", "| 任务 | 策略 | 机器 | 步数 | batch | 最终 loss | 时长 | 状态 |", "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        if r["kind"] != "train":
            continue
        lines.append(
            f"| {r['name']} | {r['policy']} | {r['runner']} | {r['current_step']}/{r['steps']} | "
            f"{r['batch_size']} | {fmt(r['final_loss'], 3)} | {fmt(r['duration_min'], 0, ' min')} | {r['state']} |"
        )

    if evaluated:
        lines += ["", "## 2. 普通评估（离线开环）", "",
                  "| 模型 | avg_loss | 动作 MAE | 相对朴素基线 | 视觉敏感性 | 语言敏感性 |", "|---|---|---|---|---|---|"]
        for r in evaluated:
            v = r["validation"]
            lines.append(
                f"| {r['name']} | {fmt(v['avg_loss'], 3)} | {fmt(v['action_mae'], 2, '°')} | "
                f"{fmt(v['mae_vs_naive'], 3)} | {fmt(v['vision_sensitivity'], 2)} | "
                f"{fmt(v['language_sensitivity'], 2)} |"
            )

    if simmed:
        lines += ["", "## 3. 仿真评估（MuJoCo 闭环）", "",
                  "| 模型 | 成功率 | 95% CI | 成功/总集数 | 最大抬升 | 夹爪-球最小距离 |", "|---|---|---|---|---|---|"]
        for r in simmed:
            s = r["sim"]
            ci = s.get("success_ci95")
            ci_txt = "—" if not ci else f"{ci[0]:.1f}%–{ci[1]:.1f}%"
            lines.append(
                f"| {r['name']} | {s['success_rate']:.0f}% | {ci_txt} | {s['n_success']}/{s['n_episodes']} | "
                f"{fmt(None if s['max_lift_m'] is None else s['max_lift_m'] * 100, 1, ' cm')} | "
                f"{fmt(None if s['min_gripper_ball_m'] is None else s['min_gripper_ball_m'] * 100, 1, ' cm')} |"
            )
        lines += ["", f"> 样本量只有 {simmed[0]['sim']['n_episodes']} 集，区间很宽；"
                      "比较模型时应看区间是否重叠，而不是只看点估计。"]

    insights = _insights(models, runs)
    if insights:
        lines += ["", "## 4. 结论", ""]
        for item in insights:
            lines.append(f"- **{item['title']}** — {item['body']}")

    failed = [r for r in runs if r["state"] == "failed"]
    if failed:
        lines += ["", "## 5. 失败归因", ""]
        for r in failed:
            d = r.get("diagnosis") or {}
            lines.append(f"- **{r['name']}**：{d.get('title', '未识别的失败')}")
            if d.get("evidence"):
                lines.append(f"  - 证据：`{d['evidence']}`")
            if d.get("fix"):
                lines.append(f"  - 修法：{d['fix']}")

    return "\n".join(lines) + "\n"


@app.get("/api/report.md", response_class=PlainTextResponse)
def api_report() -> PlainTextResponse:
    return PlainTextResponse(
        _report_markdown(load_runs()),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="leforge-report.md"'},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8010")), log_level="warning")
