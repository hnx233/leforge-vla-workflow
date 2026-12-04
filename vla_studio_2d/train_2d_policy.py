"""Train GlobalVLA2DNet (Set-Transformer over ALL objects, zones, obstacles, and arm) and evaluate 100 unseen scenes."""
import json
import math
import os
import random
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from env_2d import (
    HEIGHT,
    HOME_X,
    HOME_Y,
    MAX_OBJECTS,
    MAX_OBSTACLES,
    MAX_ZONES,
    STEP_PX,
    STRICT_HIT_PAD,
    TOKEN_DIM,
    WIDTH,
    ZONES,
    encode_global_scene,
    generate_global_expert_episode,
    is_inside_zone,
    point_blocked,
    sample_global_scenario,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")


class GlobalVLA2DNet(nn.Module):
    """Reads ALL scene entities globally via Multi-Head Self-Attention, then outputs chunk=4 (dx, dy, grip, done)."""

    def __init__(self, token_dim: int = TOKEN_DIM, d_model: int = 128, nhead: int = 4, num_layers: int = 2, out_dim: int = 16):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(token_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.type_emb = nn.Embedding(4, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, out_dim),
        )

    def forward(self, tokens: torch.Tensor, type_ids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # tokens: [B, T, 16], type_ids: [B, T], valid_mask: [B, T] (True=valid)
        x = self.proj(tokens) + self.type_emb(type_ids)
        pad_mask = ~valid_mask
        h = self.encoder(x, src_key_padding_mask=pad_mask)
        arm_repr = h[:, 0, :]
        w = valid_mask.unsqueeze(-1).float()
        scene_pool = (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        return self.head(torch.cat([arm_repr, scene_pool], dim=-1))


@torch.no_grad()
def evaluate_closed_loop(model: nn.Module, device: torch.device, n_episodes: int = 100, seed: int = 2026) -> Dict:
    model.eval()
    rng = random.Random(seed)
    successes = 0
    collisions = 0
    overlaps = 0
    steps_taken: List[int] = []
    infer_times_ms: List[float] = []
    buckets = {
        "le7": {"label": "≤7 物体", "episodes": 0, "success": 0, "collisions": 0, "overlaps": 0},
        "m8_12": {"label": "8–12 物体", "episodes": 0, "success": 0, "collisions": 0, "overlaps": 0},
        "m13_18": {"label": "13–18 物体", "episodes": 0, "success": 0, "collisions": 0, "overlaps": 0},
    }

    for _ in range(n_episodes):
        sc = sample_global_scenario(rng)
        objects = [dict(o) for o in sc["objects"]]
        n_sc_obj = len(objects)
        b_key = "le7" if n_sc_obj <= 7 else ("m8_12" if n_sc_obj <= 12 else "m13_18")
        buckets[b_key]["episodes"] += 1
        obstacles = sc["obstacles"]
        t_idx = sc["target_idx"]
        dz_idx = sc["dest_zone_idx"]

        ax, ay = HOME_X, HOME_Y
        grip = 1.0
        holding_idx = -1
        collided = False
        succeeded = False
        step_cnt = 0

        for step_idx in range(190):
            step_cnt = step_idx + 1
            toks, tids, mask = encode_global_scene(ax, ay, grip, holding_idx, objects, ZONES, obstacles, t_idx, dz_idx)
            t0 = time.perf_counter()
            t_t = torch.tensor([toks], dtype=torch.float32, device=device)
            id_t = torch.tensor([tids], dtype=torch.long, device=device)
            m_t = torch.tensor([mask], dtype=torch.bool, device=device)
            pred = model(t_t, id_t, m_t)[0].cpu().tolist()
            infer_times_ms.append((time.perf_counter() - t0) * 1000.0)

            dx = max(-1.0, min(1.0, pred[0])) * STEP_PX
            dy = max(-1.0, min(1.0, pred[1])) * STEP_PX
            grip_cmd = pred[2]
            done_logit = pred[3]

            ax = max(20.0, min(WIDTH - 20.0, ax + dx))
            ay = max(20.0, min(HEIGHT - 20.0, ay + dy))

            # Model itself drives gripper open/close!
            if holding_idx < 0 and grip_cmd < 0.5:
                tgt = objects[t_idx]
                if math.hypot(tgt["x"] - ax, tgt["y"] - ay) <= 24.0:
                    holding_idx = t_idx
                    grip = 0.0
            elif holding_idx >= 0 and grip_cmd >= 0.5:
                objects[holding_idx]["x"] = ax
                objects[holding_idx]["y"] = ay
                holding_idx = -1
                grip = 1.0

            if holding_idx >= 0:
                objects[holding_idx]["x"] = ax
                objects[holding_idx]["y"] = ay

            if point_blocked(ax, ay, obstacles, pad=STRICT_HIT_PAD):
                collided = True
                break

            tgt = objects[t_idx]
            goal_ok = (
                is_inside_zone(ZONES[dz_idx], tgt["x"], tgt["y"], margin=14.0)
                if dz_idx >= 0
                else (not any(is_inside_zone(z, tgt["x"], tgt["y"]) for z in ZONES))
            )
            if holding_idx < 0 and goal_ok and (done_logit > 0.5 or math.hypot(HOME_X - ax, HOME_Y - ay) <= 26.0):
                succeeded = True
                break

        if collided:
            collisions += 1
            buckets[b_key]["collisions"] += 1
        if succeeded and not collided:
            tgt = objects[t_idx]
            has_ov = any(
                i != t_idx and abs(tgt["x"] - o["x"]) < 36.0 and abs(tgt["y"] - o["y"]) < 36.0
                for i, o in enumerate(objects)
            )
            if has_ov:
                overlaps += 1
                buckets[b_key]["overlaps"] += 1
            else:
                successes += 1
                buckets[b_key]["success"] += 1
                steps_taken.append(step_cnt)

    stratified = {}
    for k, b in buckets.items():
        ep = max(1, b["episodes"])
        stratified[k] = {
            "label": b["label"],
            "episodes": b["episodes"],
            "success_count": b["success"],
            "success_rate_pct": round(100.0 * b["success"] / ep, 1) if b["episodes"] else 0.0,
            "collision_free_rate_pct": round(100.0 * (b["episodes"] - b["collisions"]) / ep, 1) if b["episodes"] else 0.0,
            "overlap_count": b["overlaps"],
        }

    return {
        "episodes": n_episodes,
        "success_count": successes,
        "success_rate_pct": round(100.0 * successes / n_episodes, 1),
        "collision_count": collisions,
        "overlap_count": overlaps,
        "collision_free_rate_pct": round(100.0 * (n_episodes - collisions) / n_episodes, 1),
        "mean_steps": round(sum(steps_taken) / max(1, len(steps_taken)), 1),
        "avg_inference_ms": round(sum(infer_times_ms) / max(1, len(infer_times_ms)), 3),
        "by_scale": stratified,
    }


def main():
    os.makedirs(CKPT_DIR, exist_ok=True)
    rng = random.Random(42)
    torch.manual_seed(42)
    np.random.seed(42)

    t_start = time.time()
    n_episodes = 1100
    print(f"1. Generating {n_episodes} multi-object (3-18) / multi-obstacle / cross-zone global scene demonstrations...")
    all_toks, all_tids, all_mask, all_y = [], [], [], []
    for _ in range(n_episodes):
        sc = sample_global_scenario(rng)
        for toks, tids, mask, tgt in generate_global_expert_episode(sc, rng, jitter_prob=0.16):
            all_toks.append(toks)
            all_tids.append(tids)
            all_mask.append(mask)
            all_y.append(tgt)

    T = np.array(all_toks, dtype=np.float32)
    ID = np.array(all_tids, dtype=np.int64)
    M = np.array(all_mask, dtype=np.bool_)
    Y = np.array(all_y, dtype=np.float32)

    ds_path = os.path.join(CKPT_DIR, "dataset_2d.npz")
    np.savez_compressed(ds_path, T=T, ID=ID, M=M, Y=Y)
    print(f"   Dataset saved: {ds_path} | samples={len(T)} | tokens={T.shape[1]}x{T.shape[2]} | out_dim={Y.shape[1]}")

    perm = np.random.permutation(len(T))
    split = int(len(T) * 0.9)
    tr_i, va_i = perm[:split], perm[split:]
    tr_ds = TensorDataset(torch.from_numpy(T[tr_i]), torch.from_numpy(ID[tr_i]), torch.from_numpy(M[tr_i]), torch.from_numpy(Y[tr_i]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"2. Training GlobalVLA2DNet (Set-Transformer) on {device}...")
    model = GlobalVLA2DNet(token_dim=TOKEN_DIM, d_model=128, nhead=4, num_layers=2, out_dim=16).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 60
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    loss_fn = nn.SmoothL1Loss(beta=0.05)

    loader = DataLoader(tr_ds, batch_size=256, shuffle=True)
    va_t = torch.from_numpy(T[va_i]).to(device)
    va_id = torch.from_numpy(ID[va_i]).to(device)
    va_m = torch.from_numpy(M[va_i]).to(device)
    va_y = torch.from_numpy(Y[va_i]).to(device)

    best_val = 1e9
    best_path = os.path.join(CKPT_DIR, "policy_2d_best.pt")
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bt, bid, bm, by in loader:
            bt, bid, bm, by = bt.to(device), bid.to(device), bm.to(device), by.to(device)
            opt.zero_grad()
            pred = model(bt, bid, bm)
            loss = loss_fn(pred, by)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(bt)
        tr_loss /= len(tr_ds)
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(va_t, va_id, va_m)
            va_loss = loss_fn(vp, va_y).item()
            va_mae_px = (vp[:, :2] - va_y[:, :2]).abs().mean().item() * STEP_PX

        if va_loss < best_val:
            best_val = va_loss
            torch.save({
                "arch": "GlobalVLA2DNet",
                "model_state": model.state_dict(),
                "token_dim": TOKEN_DIM,
                "d_model": 128,
                "nhead": 4,
                "num_layers": 2,
                "out_dim": 16,
            }, best_path)

        if ep in (1, 5, 10, 20, 30, 40, 50, 60):
            print(f"   Epoch {ep:02d}/{epochs} | train_loss={tr_loss:.5f} | val_loss={va_loss:.5f} | val_mae={va_mae_px:.2f}px")
        history.append({"epoch": ep, "train_loss": round(tr_loss, 6), "val_loss": round(va_loss, 6), "val_mae_px": round(va_mae_px, 3)})

    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    print("3. Running 100 unseen multi-object / multi-obstacle closed-loop episodes (NO phase, NO goal_x/y)...")
    eval_res = evaluate_closed_loop(model, device, n_episodes=100, seed=2026)
    elapsed = round(time.time() - t_start, 2)

    report = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_s": elapsed,
        "dataset": {
            "path": ds_path,
            "episodes": n_episodes,
            "samples": int(len(T)),
            "tokens": int(T.shape[1]),
            "token_dim": int(T.shape[2]),
            "out_dim": int(Y.shape[1]),
            "chunk_size": 4,
        },
        "model": {
            "arch": "GlobalVLA2DNet (2L Self-Attn Transformer over 29 global tokens, MAX_OBJECTS=20, n_obj=3..18, chunk=4)",
            "params": int(param_count),
            "checkpoint": best_path,
            "best_val_loss": round(best_val, 6),
            "final_train_loss": history[-1]["train_loss"],
            "final_val_mae_px": history[-1]["val_mae_px"],
        },
        "closed_loop_eval": eval_res,
        "loss_history": history,
    }
    rep_path = os.path.join(CKPT_DIR, "train_report_2d.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== GLOBAL VLA 2D TRAINING & CLOSED-LOOP EVAL REPORT ===")
    print(json.dumps({k: report[k] for k in ("device", "elapsed_s", "dataset", "model", "closed_loop_eval")}, ensure_ascii=False, indent=2))


def eval_existing_checkpoint():
    best_path = os.path.join(CKPT_DIR, "policy_2d_best.pt")
    rep_path = os.path.join(CKPT_DIR, "train_report_2d.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model = GlobalVLA2DNet(
        token_dim=ckpt.get("token_dim", TOKEN_DIM),
        d_model=ckpt.get("d_model", 128),
        nhead=ckpt.get("nhead", 4),
        num_layers=ckpt.get("num_layers", 2),
        out_dim=ckpt.get("out_dim", 16),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    eval_res = evaluate_closed_loop(model, device, n_episodes=100, seed=2026)
    with open(rep_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    report["closed_loop_eval"] = eval_res
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(eval_res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import sys
    if "--eval-only" in sys.argv:
        eval_existing_checkpoint()
    else:
        main()
