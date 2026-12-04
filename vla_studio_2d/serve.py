"""Backend server for 2D VLA Studio: serves static files, /api/plan LLM proxy, and /api/policy2d neural policy inference."""
import html as _html
import http.server
import json
import os
import socketserver
import time
import urllib.error
import urllib.parse
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("VLA_2D_PORT", "18766"))
CKPT_PATH = os.path.join(BASE_DIR, "checkpoints", "policy_2d_best.pt")
REPORT_PATH = os.path.join(BASE_DIR, "checkpoints", "train_report_2d.json")

_POLICY_STATE = {"loaded": False, "error": None, "model": None, "device": None, "report": None}


def _load_policy_2d():
    if _POLICY_STATE["loaded"]:
        return _POLICY_STATE
    try:
        import torch
        from env_2d import MAX_OBSTACLES, MAX_OBJECTS, MAX_ZONES, STEP_PX, TOKEN_DIM, ZONES, encode_global_scene
        from train_2d_policy import GlobalVLA2DNet

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=True)
        model = GlobalVLA2DNet(
            token_dim=ckpt.get("token_dim", TOKEN_DIM),
            d_model=ckpt.get("d_model", 128),
            nhead=ckpt.get("nhead", 4),
            num_layers=ckpt.get("num_layers", 2),
            out_dim=ckpt.get("out_dim", 16),
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        report = None
        if os.path.isfile(REPORT_PATH):
            with open(REPORT_PATH, "r", encoding="utf-8") as f:
                report = json.load(f)
        _POLICY_STATE.update({
            "loaded": True,
            "error": None,
            "model": model,
            "device": device,
            "torch": torch,
            "encode_global_scene": encode_global_scene,
            "ZONES": ZONES,
            "STEP_PX": STEP_PX,
            "MAX_OBJECTS": MAX_OBJECTS,
            "MAX_ZONES": MAX_ZONES,
            "MAX_OBSTACLES": MAX_OBSTACLES,
            "report": report,
        })
    except Exception as exc:
        _POLICY_STATE["error"] = str(exc)
    return _POLICY_STATE


SYSTEM_PROMPT = """You are the VLM + Task Planner inside a 2D robotics tabletop simulator (canvas 760x430).
Given the user's Chinese instruction and current scene state (objects, zones, obstacles), decompose the instruction into:
1. "slots": {"intent": short string, "target": short string, "destination": short string}
2. "tasks": an ordered list of atomic task objects. Supported atomic task types:
   - {"op": "pick_place", "object_id": "<id>", "dest_zone_id": "<blue-tray|yellow-bin>", "dest_x": <optional int>, "dest_y": <optional int>, "dest_label": "<label>"}
   - {"op": "stack", "object_id": "<src_id>", "target_object_id": "<dst_id>"}
   - {"op": "push", "object_id": "<id>", "dx": <int>, "dy": <int>, "dir_label": "<向右|向左|向上|向下|指定位置>"}
   - {"op": "move_arm", "x": <int>, "y": <int>, "label": "<description>"}
   - {"op": "evacuate", "object_id": "<id>"}
   - {"op": "reset"}

Rules:
- Only use object IDs and zone IDs present in the scene state.
- For compound instructions (e.g. "先把A放到B，再把C堆到D上"), emit multiple items in "tasks" in exact execution order.
- Reply ONLY with valid JSON matching {"slots": {...}, "tasks": [...], "reasoning": "one short Chinese sentence"}."""


class VLA2DHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)
        if path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path in ("/", "/index.html"):
            fpath = os.path.join(BASE_DIR, "index.html")
            with open(fpath, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path in ("/qa", "/QA_TEST_BRIEF.md"):
            fpath = os.path.join(BASE_DIR, "QA_TEST_BRIEF.md")
            with open(fpath, "r", encoding="utf-8") as f:
                md_text = f.read()
            if path == "/QA_TEST_BRIEF.md":
                data = md_text.encode("utf-8")
                ctype = "text/plain; charset=utf-8"
            else:
                escaped = _html.escape(md_text)
                page = (
                    "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='UTF-8'>"
                    "<title>2D VLA Studio 验收测试规则</title>"
                    "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:32px auto;padding:0 20px;background:#f8fafc;color:#0f172a}"
                    "pre{white-space:pre-wrap;background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:20px;line-height:1.6;font-size:14px}"
                    "a{color:#4f46e5;text-decoration:none;font-weight:600}</style></head>"
                    f"<body><p><a href='/'>← 返回 2D VLA Studio</a></p><pre>{escaped}</pre></body></html>"
                )
                data = page.encode("utf-8")
                ctype = "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/api/health":
            self._send_json(200, {
                "ok": True,
                "has_env_openai": bool(os.environ.get("OPENAI_API_KEY")),
                "has_env_deepseek": bool(os.environ.get("DEEPSEEK_API_KEY")),
            })
            return
        if path == "/api/policy2d/status":
            st = _load_policy_2d()
            self._send_json(200, {
                "ok": st["loaded"],
                "error": st["error"],
                "device": str(st["device"]) if st["device"] else None,
                "report": st["report"],
            })
            return
        self.send_error(404, "Not found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw)
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
            return

        if parsed.path == "/api/policy2d/step":
            self._handle_policy2d_step(body)
            return
        if parsed.path == "/api/plan":
            self._handle_llm_plan(body)
            return
        self.send_error(404, "Not found")

    def _handle_policy2d_step(self, body):
        st = _load_policy_2d()
        if not st["loaded"]:
            self._send_json(200, {"ok": False, "error": st["error"] or "2D policy not loaded"})
            return
        torch = st["torch"]
        model = st["model"]
        device = st["device"]
        encode_global_scene = st["encode_global_scene"]
        step_px = st["STEP_PX"]

        raw_objects = body.get("objects") or []
        objects = []
        for o in raw_objects:
            objects.append({
                "id": o.get("id", ""),
                "x": float(o["x"]),
                "y": float(o["y"]),
                "kind": o.get("kind") or o.get("shape") or o.get("type") or "cube",
                "w": float(o.get("w", 40)),
                "h": float(o.get("h", 40)),
            })
        if not objects:
            self._send_json(400, {"ok": False, "error": "objects array is required for GlobalVLA2DNet"})
            return

        zones = body.get("zones") or st["ZONES"]
        obstacles = [
            {
                "x": float(ob["x"]),
                "y": float(ob["y"]),
                "w": float(ob.get("w", 36)),
                "h": float(ob.get("h", 110)),
            }
            for ob in (body.get("obstacles") or [])
        ]

        target_obj_idx = body.get("target_obj_idx")
        if target_obj_idx is None:
            t_id = body.get("target_obj_id")
            target_obj_idx = next((i for i, o in enumerate(objects) if o["id"] == t_id), 0)
        else:
            target_obj_idx = int(target_obj_idx)

        holding_idx = body.get("holding_idx")
        if holding_idx is None:
            h_id = body.get("holding_id")
            holding_idx = next((i for i, o in enumerate(objects) if o["id"] == h_id), -1) if h_id else -1
        else:
            holding_idx = int(holding_idx)

        dest_zone_idx = body.get("dest_zone_idx")
        if dest_zone_idx is None:
            dz_id = body.get("dest_zone_id")
            if not dz_id or dz_id in ("table", "evacuate"):
                dest_zone_idx = -1
            else:
                dest_zone_idx = next((i for i, z in enumerate(zones) if z.get("id") == dz_id), -1)
        else:
            dest_zone_idx = int(dest_zone_idx)

        gripper_open = float(body.get("gripper_open", 1.0 if holding_idx < 0 else 0.0))

        toks, tids, mask = encode_global_scene(
            float(body["arm_x"]),
            float(body["arm_y"]),
            gripper_open,
            holding_idx,
            objects,
            zones,
            obstacles,
            target_obj_idx,
            dest_zone_idx,
        )
        t0 = time.perf_counter()
        with torch.no_grad():
            t_t = torch.tensor([toks], dtype=torch.float32, device=device)
            id_t = torch.tensor([tids], dtype=torch.long, device=device)
            m_t = torch.tensor([mask], dtype=torch.bool, device=device)
            pred = model(t_t, id_t, m_t)[0].cpu().tolist()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        chunk = []
        for k in range(4):
            dx = max(-1.0, min(1.0, pred[k * 4])) * step_px
            dy = max(-1.0, min(1.0, pred[k * 4 + 1])) * step_px
            grip = float(pred[k * 4 + 2])
            done = float(pred[k * 4 + 3])
            chunk.append({
                "dx": round(dx, 2),
                "dy": round(dy, 2),
                "grip": round(grip, 3),
                "done": round(done, 3),
            })

        self._send_json(200, {
            "ok": True,
            "dx": chunk[0]["dx"],
            "dy": chunk[0]["dy"],
            "grip": chunk[0]["grip"],
            "done": chunk[0]["done"],
            "chunk": chunk,
            "latency_ms": dt_ms,
            "max_objects": st["MAX_OBJECTS"],
            "input_objects": len(objects),
            "truncated_objects": max(0, len(objects) - st["MAX_OBJECTS"]),
            "truncated_obstacles": max(0, len(obstacles) - st["MAX_OBSTACLES"]),
            "token_count": int(sum(1 for m in mask if m)),
            "total_tokens": len(toks),
        })

    def _handle_llm_plan(self, body):
        base_url = (body.get("base_url") or os.environ.get("OPENAI_BASE_URL") or "https://api.deepseek.com/v1").rstrip("/")
        model = body.get("model") or "deepseek-chat"
        api_key = (body.get("api_key") or "").strip()
        if not api_key:
            if "deepseek" in base_url:
                api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
            else:
                api_key = os.environ.get("OPENAI_API_KEY", "").strip()

        is_local = ("127.0.0.1" in base_url) or ("localhost" in base_url)
        if not api_key and not is_local:
            self._send_json(200, {"ok": False, "reason": "no_api_key", "error": "未配置 API Key（且非本地 Ollama 地址）"})
            return

        scene_ctx = {
            "prompt": body.get("prompt", ""),
            "objects": body.get("objects", []),
            "zones": body.get("zones", []),
            "obstacles": body.get("obstacles", []),
        }
        req_payload = {
            "model": model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(scene_ctx, ensure_ascii=False)},
            ],
        }
        if not is_local:
            req_payload["response_format"] = {"type": "json_object"}

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(req_payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
            content = resp_data["choices"][0]["message"]["content"].strip()
            if content.startswith("```"):
                content = content.strip("`")
                if content.startswith("json"):
                    content = content[4:].strip()
            plan = json.loads(content)
            self._send_json(200, {"ok": True, "plan": plan, "model": model})
        except urllib.error.HTTPError as he:
            detail = he.read().decode("utf-8", errors="replace")[:300]
            self._send_json(200, {"ok": False, "reason": "http_error", "error": f"LLM HTTP {he.code}: {detail}"})
        except urllib.error.URLError as ue:
            reason_str = str(getattr(ue, "reason", ue))
            if is_local or "11434" in base_url:
                msg = f"无法连接本地 Ollama（{base_url}），请确认服务已启动"
            else:
                msg = f"无法连接 LLM 接口（{base_url}）：{reason_str}"
            self._send_json(200, {"ok": False, "reason": "connection_error", "error": msg})
        except Exception as exc:
            self._send_json(200, {"ok": False, "reason": "request_error", "error": str(exc)})

    def _send_json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        pass


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


if __name__ == "__main__":
    st = _load_policy_2d()
    print(f"Serving 2D VLA Studio at http://127.0.0.1:{PORT}/ (policy2d loaded={st['loaded']} dev={st['device']})")
    with ThreadingHTTPServer(("127.0.0.1", PORT), VLA2DHandler) as httpd:
        httpd.serve_forever()
