"""Global-scene 2D tabletop environment, multi-obstacle A* expert, and tokenized global scene representation.

Unlike procedural phase-based controllers, the policy receives ALL objects, ALL zones,
and ALL obstacles as a global scene token set (with NO phase index and NO explicit goal_x/goal_y).
"""
import heapq
import math
import random
from typing import Dict, List, Tuple

WIDTH = 760
HEIGHT = 430
DIAG = math.hypot(WIDTH, HEIGHT)
HOME_X = 110.0
HOME_Y = 215.0
STEP_PX = 16.0
OBS_PAD = 28.0
STRICT_HIT_PAD = 6.0

MAX_OBJECTS = 20
MAX_ZONES = 2
MAX_OBSTACLES = 6
TOKEN_DIM = 16

ZONES = [
    {"id": "blue-tray", "x": 545, "y": 24, "w": 185, "h": 174},
    {"id": "yellow-bin", "x": 545, "y": 218, "w": 185, "h": 194},
]


def point_blocked(x: float, y: float, obstacles: List[Dict], pad: float = OBS_PAD) -> bool:
    for ob in obstacles:
        if (
            ob["x"] - ob["w"] / 2 - pad <= x <= ob["x"] + ob["w"] / 2 + pad
            and ob["y"] - ob["h"] / 2 - pad <= y <= ob["y"] + ob["h"] / 2 + pad
        ):
            return True
    return False


def segment_blocked(x1: float, y1: float, x2: float, y2: float, obstacles: List[Dict], pad: float = OBS_PAD) -> bool:
    if not obstacles:
        return False
    dist = math.hypot(x2 - x1, y2 - y1)
    steps = max(4, int(math.ceil(dist / 8.0)))
    for i in range(1, steps):
        t = i / steps
        if point_blocked(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, obstacles, pad):
            return True
    return False


def is_inside_zone(zone: Dict, x: float, y: float, margin: float = 0.0) -> bool:
    return (
        zone["x"] + margin <= x <= zone["x"] + zone["w"] - margin
        and zone["y"] + margin <= y <= zone["y"] + zone["h"] - margin
    )


def plan_astar_waypoints(sx: float, sy: float, tx: float, ty: float, obstacles: List[Dict], pad: float = OBS_PAD) -> List[Tuple[float, float]]:
    if not segment_blocked(sx, sy, tx, ty, obstacles, pad):
        return [(tx, ty)]

    cell = 20
    cols = WIDTH // cell
    rows = HEIGHT // cell

    def to_cell(x: float, y: float) -> Tuple[int, int]:
        return (
            max(1, min(cols - 2, round(x / cell))),
            max(1, min(rows - 2, round(y / cell))),
        )

    sc, sr = to_cell(sx, sy)
    tc, tr = to_cell(tx, ty)
    dirs = [
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414),
    ]

    pq: List[Tuple[float, int, int]] = [(0.0, sc, sr)]
    came: Dict[Tuple[int, int], Tuple[int, int]] = {}
    g_score: Dict[Tuple[int, int], float] = {(sc, sr): 0.0}

    while pq:
        _, c, r = heapq.heappop(pq)
        if (c, r) == (tc, tr):
            raw: List[Tuple[float, float]] = []
            cur = (tc, tr)
            while cur != (sc, sr):
                raw.append((cur[0] * cell, cur[1] * cell))
                cur = came[cur]
            raw.reverse()
            if not raw:
                return [(tx, ty)]
            raw[-1] = (tx, ty)
            smoothed: List[Tuple[float, float]] = []
            anchor = (sx, sy)
            for i, pt in enumerate(raw):
                if i == len(raw) - 1 or segment_blocked(anchor[0], anchor[1], raw[i + 1][0], raw[i + 1][1], obstacles, pad):
                    smoothed.append(pt)
                    anchor = pt
            return smoothed

        for dc, dr, cost in dirs:
            nc, nr = c + dc, r + dr
            if nc < 1 or nc >= cols - 1 or nr < 1 or nr >= rows - 1:
                continue
            wx, wy = nc * cell, nr * cell
            if (nc, nr) != (tc, tr) and (nc, nr) != (sc, sr) and point_blocked(wx, wy, obstacles, pad):
                continue
            ng = g_score[(c, r)] + cost
            if ng < g_score.get((nc, nr), 1e18):
                g_score[(nc, nr)] = ng
                came[(nc, nr)] = (c, r)
                h = math.hypot(tc - nc, tr - nr) + 1e-4 * nr
                heapq.heappush(pq, (ng + h, nc, nr))

    # 不可达：A* open 清空仍未找到路径。禁止退化直线（会穿模），返回 None 交由上层判断。
    return None


def find_free_zone_spot(zone: Dict, objects: List[Dict], target_idx: int, obstacles: List[Dict]) -> Tuple[float, float]:
    """Deterministic collision-free spot inside `zone` avoiding all other objects and obstacles (up to 12 slots)."""
    x_min, x_max = zone["x"] + 24, zone["x"] + zone["w"] - 24
    y_min, y_max = zone["y"] + 38, zone["y"] + zone["h"] - 24

    tier_specs = [
        ((2, 2), 48.0, 56.0),
        ((3, 2), 48.0, 54.0),
        ((3, 3), 44.0, 48.0),
        ((4, 3), 43.0, 48.0),
    ]
    for (cols, rows), min_dx, min_dy in tier_specs:
        cands: List[Tuple[float, float]] = []
        for r in range(rows):
            for c in range(cols):
                cands.append((
                    round(x_min + (c / (cols - 1)) * (x_max - x_min)),
                    round(y_min + (r / (rows - 1)) * (y_max - y_min)),
                ))
        for cx, cy in cands:
            if point_blocked(cx, cy, obstacles, 18.0):
                continue
            if all(i == target_idx or abs(cx - o["x"]) >= min_dx or abs(cy - o["y"]) >= min_dy for i, o in enumerate(objects)):
                return cx, cy

    for y in range(int(y_min), int(y_max) + 1, 6):
        for x in range(int(x_min), int(x_max) + 1, 6):
            if point_blocked(x, y, obstacles, 18.0):
                continue
            if all(i == target_idx or abs(x - o["x"]) >= 43.0 or abs(y - o["y"]) >= 48.0 for i, o in enumerate(objects)):
                return float(x), float(y)
    return float((x_min + x_max) / 2), float((y_min + y_max) / 2)


def find_free_table_spot(objects: List[Dict], target_idx: int, obstacles: List[Dict]) -> Tuple[float, float]:
    """Deterministic collision-free staging spot on left/middle table outside all zones."""
    for min_dx, min_dy in ((50.0, 56.0), (42.0, 46.0)):
        for x in range(165, 435, 18):
            for y in range(65, 380, 18):
                if any(is_inside_zone(z, x, y) for z in ZONES):
                    continue
                if point_blocked(x, y, obstacles, OBS_PAD + 4):
                    continue
                ok = True
                for i, o in enumerate(objects):
                    if i == target_idx:
                        continue
                    if abs(x - o["x"]) < min_dx and abs(y - o["y"]) < min_dy:
                        ok = False
                        break
                if ok:
                    return float(x), float(y)
    return 200.0, 220.0


def encode_global_scene(
    arm_x: float,
    arm_y: float,
    gripper_open: float,
    holding_idx: int,
    objects: List[Dict],
    zones: List[Dict],
    obstacles: List[Dict],
    target_obj_idx: int,
    dest_zone_idx: int,  # -1 means evacuate to main table
) -> Tuple[List[List[float]], List[int], List[bool]]:
    """Build global multi-entity token sequence (1 arm + 20 obj + 2 zone + 6 obs = 29 tokens, 16-dim each).

    NO phase flag and NO goal_x/goal_y shortcut are provided.
    """
    tokens: List[List[float]] = []
    type_ids: List[int] = []
    valid_mask: List[bool] = []

    is_evac = 1.0 if dest_zone_idx < 0 else 0.0
    tgt = objects[target_obj_idx]
    tgt_delivered = (
        1.0
        if (
            holding_idx < 0
            and (
                is_inside_zone(zones[dest_zone_idx], tgt["x"], tgt["y"], margin=18.0)
                if dest_zone_idx >= 0
                else (not any(is_inside_zone(z, tgt["x"], tgt["y"]) for z in zones))
            )
        )
        else 0.0
    )

    # Token 0: Arm state
    tokens.append([
        arm_x / WIDTH,
        arm_y / HEIGHT,
        gripper_open,
        1.0 if holding_idx >= 0 else 0.0,
        HOME_X / WIDTH,
        HOME_Y / HEIGHT,
        (HOME_X - arm_x) / WIDTH,
        (HOME_Y - arm_y) / HEIGHT,
        is_evac,
        tgt_delivered,
        len(objects) / MAX_OBJECTS,
        len(obstacles) / MAX_OBSTACLES,
        0.0, 0.0, 0.0, 0.0,
    ])
    type_ids.append(0)
    valid_mask.append(True)

    # Tokens 1..MAX_OBJECTS: All objects globally
    for i in range(MAX_OBJECTS):
        if i < len(objects):
            o = objects[i]
            kind = o.get("kind", "cube")
            in_dest = 1.0 if (dest_zone_idx >= 0 and is_inside_zone(zones[dest_zone_idx], o["x"], o["y"], margin=18.0)) else 0.0
            in_any = 1.0 if any(is_inside_zone(z, o["x"], o["y"]) for z in zones) else 0.0
            tokens.append([
                o["x"] / WIDTH,
                o["y"] / HEIGHT,
                (o["x"] - arm_x) / WIDTH,
                (o["y"] - arm_y) / HEIGHT,
                math.hypot(o["x"] - arm_x, o["y"] - arm_y) / DIAG,
                1.0 if kind == "cube" else 0.0,
                1.0 if kind == "ball" else 0.0,
                1.0 if kind == "bottle" else 0.0,
                1.0 if i == holding_idx else 0.0,
                1.0 if i == target_obj_idx else 0.0,
                in_dest,
                in_any,
                o.get("w", 40) / WIDTH,
                o.get("h", 40) / HEIGHT,
                is_evac if i == target_obj_idx else 0.0,
                0.0,
            ])
            valid_mask.append(True)
        else:
            tokens.append([0.0] * TOKEN_DIM)
            valid_mask.append(False)
        type_ids.append(1)

    # Tokens for ALL zones
    for zi in range(MAX_ZONES):
        if zi < len(zones):
            z = zones[zi]
            cx = z["x"] + z["w"] / 2.0
            cy = z["y"] + z["h"] / 2.0
            occ = sum(1 for o in objects if is_inside_zone(z, o["x"], o["y"]))
            tokens.append([
                cx / WIDTH,
                cy / HEIGHT,
                z["x"] / WIDTH,
                z["y"] / HEIGHT,
                z["w"] / WIDTH,
                z["h"] / HEIGHT,
                (cx - arm_x) / WIDTH,
                (cy - arm_y) / HEIGHT,
                occ / 6.0,
                1.0 if zi == dest_zone_idx else 0.0,
                is_evac,
                0.0, 0.0, 0.0, 0.0, 0.0,
            ])
            valid_mask.append(True)
        else:
            tokens.append([0.0] * TOKEN_DIM)
            valid_mask.append(False)
        type_ids.append(2)

    # Tokens for ALL obstacles
    for oi in range(MAX_OBSTACLES):
        if oi < len(obstacles):
            ob = obstacles[oi]
            ox, oy, ow, oh = ob["x"], ob["y"], ob["w"], ob["h"]
            tokens.append([
                ox / WIDTH,
                oy / HEIGHT,
                ow / WIDTH,
                oh / HEIGHT,
                (ox - arm_x) / WIDTH,
                (oy - arm_y) / HEIGHT,
                (arm_x - (ox - ow / 2.0 - OBS_PAD)) / WIDTH,
                ((ox + ow / 2.0 + OBS_PAD) - arm_x) / WIDTH,
                (arm_y - (oy - oh / 2.0 - OBS_PAD)) / HEIGHT,
                ((oy + oh / 2.0 + OBS_PAD) - arm_y) / HEIGHT,
                1.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
            ])
            valid_mask.append(True)
        else:
            tokens.append([0.0] * TOKEN_DIM)
            valid_mask.append(False)
        type_ids.append(3)

    return tokens, type_ids, valid_mask


def sample_global_scenario(rng: random.Random) -> Dict:
    n_obs = rng.choices([0, 1, 2], weights=[0.1, 0.6, 0.3])[0]
    obstacles: List[Dict] = []
    for i in range(n_obs):
        for _ in range(40):
            ox = rng.uniform(330, 505)
            oy = rng.uniform(85, 340)
            ow = rng.uniform(36, 48)
            oh = rng.uniform(76, 114)
            if all(abs(ox - prev["x"]) > 75 or abs(oy - prev["y"]) > 110 for prev in obstacles):
                obstacles.append({"id": f"obs-{i+1}", "x": ox, "y": oy, "w": ow, "h": oh})
                break

    n_obj = rng.randint(3, 18)
    kinds = ["cube", "ball", "bottle"]
    objects: List[Dict] = []
    min_dx, min_dy = (42, 48) if n_obj > 9 else (48, 56)
    for i in range(n_obj):
        kind = rng.choice(kinds)
        in_zone_seed = (i > 0 and rng.random() < (0.35 if n_obj > 9 else 0.25))
        placed = False
        for attempt in range(100):
            use_zone = in_zone_seed and attempt < 60
            if use_zone:
                z = rng.choice(ZONES)
                x = rng.uniform(z["x"] + 28, z["x"] + z["w"] - 28)
                y = rng.uniform(z["y"] + 64, z["y"] + z["h"] - 30)
            else:
                x = rng.uniform(160, 440)
                y = rng.uniform(62, 380)
            if point_blocked(x, y, obstacles, OBS_PAD + 4):
                continue
            if all(abs(x - p["x"]) >= min_dx or abs(y - p["y"]) >= min_dy for p in objects):
                objects.append({"id": f"obj-{i}", "kind": kind, "x": x, "y": y, "w": 40, "h": 40})
                placed = True
                break
        if not placed and len(objects) < 3:
            objects.append({"id": f"obj-{i}", "kind": kind, "x": 180.0 + 55.0 * i, "y": 140.0, "w": 40, "h": 40})

    if not objects:
        objects.append({"id": "obj-0", "kind": "cube", "x": 300.0, "y": 140.0, "w": 40, "h": 40})

    in_zone_indices = [i for i, o in enumerate(objects) if any(is_inside_zone(z, o["x"], o["y"]) for z in ZONES)]
    zone_counts = [sum(1 for o in objects if is_inside_zone(z, o["x"], o["y"])) for z in ZONES]
    if in_zone_indices and rng.random() < 0.45:
        target_idx = rng.choice(in_zone_indices)
        src_zone_idx = next((zi for zi, z in enumerate(ZONES) if is_inside_zone(z, objects[target_idx]["x"], objects[target_idx]["y"])), 0)
        other_z = 1 - src_zone_idx
        if zone_counts[other_z] < 9 and rng.random() < 0.55:
            # Cross-zone transfer (e.g., blue-tray -> yellow-bin or yellow-bin -> blue-tray)
            dest_zone_idx = other_z
        else:
            # Evacuate from zone to main table
            dest_zone_idx = -1
    else:
        outside = [i for i in range(len(objects)) if i not in in_zone_indices]
        target_idx = rng.choice(outside) if outside else 0
        src_zone_idx = next((zi for zi, z in enumerate(ZONES) if is_inside_zone(z, objects[target_idx]["x"], objects[target_idx]["y"])), -1)
        avail_zones = [zi for zi, cnt in enumerate(zone_counts) if zi != src_zone_idx and cnt < 9]
        if avail_zones:
            dest_zone_idx = rng.choice(avail_zones)
        else:
            dest_zone_idx = -1

    return {
        "objects": objects,
        "obstacles": obstacles,
        "target_idx": target_idx,
        "dest_zone_idx": dest_zone_idx,
    }


def expert_step_towards(ax: float, ay: float, tx: float, ty: float, obstacles: List[Dict]):
    wps = plan_astar_waypoints(ax, ay, tx, ty, obstacles, OBS_PAD)
    if not wps:
        return None
    wx, wy = wps[0]
    vx, vy = wx - ax, wy - ay
    d = math.hypot(vx, vy)
    if d <= STEP_PX:
        return vx, vy
    return vx * (STEP_PX / d), vy * (STEP_PX / d)


def generate_global_expert_episode(sc: Dict, rng: random.Random, jitter_prob: float = 0.16) -> List[Tuple[List[List[float]], List[int], List[bool], List[float]]]:
    """Generate trajectory where grip_cmd signals grasp/release AT arrival BEFORE holding flips."""
    objects = [dict(o) for o in sc["objects"]]
    obstacles = sc["obstacles"]
    t_idx = sc["target_idx"]
    dz_idx = sc["dest_zone_idx"]

    if dz_idx >= 0:
        dest_x, dest_y = find_free_zone_spot(ZONES[dz_idx], objects, t_idx, obstacles)
    else:
        dest_x, dest_y = find_free_table_spot(objects, t_idx, obstacles)

    # 不可达保护：目标或落点无避障路径时，跳过该 episode，绝不示范穿模直线。
    tgt0 = objects[t_idx]
    if plan_astar_waypoints(HOME_X, HOME_Y, tgt0["x"], tgt0["y"], obstacles) is None:
        return []
    if plan_astar_waypoints(tgt0["x"], tgt0["y"], dest_x, dest_y, obstacles) is None:
        return []

    ax, ay = HOME_X, HOME_Y
    grip = 1.0
    holding_idx = -1
    delivered = False
    raw_steps = []

    for _ in range(220):
        tgt = objects[t_idx]
        if not delivered:
            if holding_idx < 0:
                gx, gy = tgt["x"], tgt["y"]
                toks, tids, mask = encode_global_scene(ax, ay, grip, holding_idx, objects, ZONES, obstacles, t_idx, dz_idx)
                dist = math.hypot(gx - ax, gy - ay)
                if dist <= 18.0:
                    # Emit grasp command (grip_cmd=0.0) BEFORE holding flips!
                    raw_steps.append((toks, tids, mask, (gx - ax) / STEP_PX, (gy - ay) / STEP_PX, 0.0, 0.0))
                    ax, ay = gx, gy
                    holding_idx = t_idx
                    grip = 0.0
                    continue
                sdx, sdy = expert_step_towards(ax, ay, gx, gy, obstacles)
                if sdx is None:
                    return []
                raw_steps.append((toks, tids, mask, sdx / STEP_PX, sdy / STEP_PX, 1.0, 0.0))
            else:
                gx, gy = dest_x, dest_y
                toks, tids, mask = encode_global_scene(ax, ay, grip, holding_idx, objects, ZONES, obstacles, t_idx, dz_idx)
                dist = math.hypot(gx - ax, gy - ay)
                if dist <= 18.0:
                    # Emit release command (grip_cmd=1.0) BEFORE releasing!
                    raw_steps.append((toks, tids, mask, (gx - ax) / STEP_PX, (gy - ay) / STEP_PX, 1.0, 0.0))
                    ax, ay = gx, gy
                    holding_idx = -1
                    grip = 1.0
                    tgt["x"], tgt["y"] = ax, ay
                    delivered = True
                    continue
                sdx, sdy = expert_step_towards(ax, ay, gx, gy, obstacles)
                if sdx is None:
                    return []
                raw_steps.append((toks, tids, mask, sdx / STEP_PX, sdy / STEP_PX, 0.0, 0.0))
        else:
            gx, gy = HOME_X, HOME_Y
            toks, tids, mask = encode_global_scene(ax, ay, grip, holding_idx, objects, ZONES, obstacles, t_idx, dz_idx)
            if math.hypot(gx - ax, gy - ay) <= 18.0:
                raw_steps.append((toks, tids, mask, 0.0, 0.0, 1.0, 1.0))
                break
            sdx, sdy = expert_step_towards(ax, ay, gx, gy, obstacles)
            if sdx is None:
                return []
            raw_steps.append((toks, tids, mask, sdx / STEP_PX, sdy / STEP_PX, 1.0, 0.0))

        ax += sdx
        ay += sdy
        if rng.random() < jitter_prob:
            jx, jy = rng.gauss(0.0, 3.8), rng.gauss(0.0, 3.8)
            if not point_blocked(ax + jx, ay + jy, obstacles, OBS_PAD - 2):
                ax = max(30.0, min(WIDTH - 30.0, ax + jx))
                ay = max(30.0, min(HEIGHT - 30.0, ay + jy))
        if holding_idx >= 0:
            objects[holding_idx]["x"] = ax
            objects[holding_idx]["y"] = ay

    samples = []
    n = len(raw_steps)
    for i in range(n):
        toks, tids, mask = raw_steps[i][0], raw_steps[i][1], raw_steps[i][2]
        tgt_vec: List[float] = []
        for k in range(4):
            idx = min(n - 1, i + k)
            tgt_vec.extend([raw_steps[idx][3], raw_steps[idx][4], raw_steps[idx][5], raw_steps[idx][6]])
        samples.append((toks, tids, mask, tgt_vec))
    return samples
