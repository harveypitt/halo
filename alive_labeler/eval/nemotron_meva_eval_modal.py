"""Full 118-clip / 944-keyframe MEVA validation for Nemotron 3.5 Lightning Stage 2.

Runs on 4 parallel Modal H200:1 shards using vLLM 0.32.0 with exact apples-to-apples
parity against the Qwen3-VL-4B MEVA search-ablation harness:
  1. Nemotron Stage 2 (own review only)
  2. Nemotron Stage 2 (own review + selected crop zoom)  [analog of Zoom LoRA]
  3. Nemotron Stage 2 + selected crop (shared v1 review) [analog of Zoom LoRA + selected crop]
  4. Nemotron Stage 2 + forced tile (shared v1 review)   [analog of Zoom LoRA + forced tile]
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import re
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import modal

VOLUME_NAME = "halo-meva-fullframe-smoke-v1"
ROOT = Path("/mnt/halo")
CKPT_PATH = ROOT / "nemotron-stage2-v1-ckpt" / "checkpoint-658"
VAL_ROOT = ROOT / "meva-validation-inputs"
SHARED_TRACKS_PATH = ROOT / "meva-search-control-v1-tracks.json"
OUT_ROOT = ROOT / "nemotron-stage2-meva-eval-v1"

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
CPU_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

CLASSES = ("person", "vehicle", "bike")
COORDINATES = "Use integer XYXY coordinates from 0 to 1000 relative to the full frame, not the zoom."
ZOOM_TOOL = {
    "type": "function",
    "function": {
        "name": "zoom",
        "description": "Inspect one region of the source frame at higher resolution. Use full-frame XYXY, 0 to 1000.",
        "parameters": {
            "type": "object",
            "properties": {
                "x1": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y1": {"type": "integer", "minimum": 0, "maximum": 1000},
                "x2": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y2": {"type": "integer", "minimum": 0, "maximum": 1000},
            },
            "required": ["x1", "y1", "x2", "y2"],
            "additionalProperties": False,
        },
    },
}

app = modal.App("nemotron-stage2-meva-eval-v1")
volume = modal.Volume.from_name(VOLUME_NAME)

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .pip_install("modal", "pillow", "httpx")
    .entrypoint([])
)
cpu_image = (
    modal.Image.from_registry(CPU_IMAGE, add_python=None)
    .pip_install("scipy", "pyyaml")
    .entrypoint([])
)


# ---------------------------------------------------------------------------
# Geometry & image helpers (matching alive_labeler/sft_full_frame.py)
# ---------------------------------------------------------------------------
def _quantize(box: list[float]) -> list[int]:
    return [round(c * 1000) for c in box]


def _union(boxes: list[list[float]]) -> list[float]:
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def _window(boxes: list[list[float]], *, margin: float, minimum: float = 0.0) -> list[float]:
    x, y, r, b = _union(boxes)
    dx = max((r - x) * margin, (minimum - (r - x)) / 2)
    dy = max((b - y) * margin, (minimum - (b - y)) / 2)
    return [max(0.0, x - dx), max(0.0, y - dy), min(1.0, r + dx), min(1.0, b + dy)]


def _pixel_window(bounds: list[float], size: tuple[int, int]) -> tuple[int, int, int, int]:
    w, h = size
    x1 = max(0, min(w - 1, math.floor(bounds[0] * w)))
    y1 = max(0, min(h - 1, math.floor(bounds[1] * h)))
    x2 = max(x1 + 1, min(w, math.ceil(bounds[2] * w)))
    y2 = max(y1 + 1, min(h, math.ceil(bounds[3] * h)))
    return (x1, y1, x2, y2)


def _overlaps(a: list[float], b: list[float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _local_box(box: list[float], bounds: list[float]) -> list[float]:
    x, y, r, b = bounds
    span_x = max(1e-6, r - x)
    span_y = max(1e-6, b - y)
    return [
        min(1.0, max(0.0, (box[0] - x) / span_x)),
        min(1.0, max(0.0, (box[1] - y) / span_y)),
        min(1.0, max(0.0, (box[2] - x) / span_x)),
        min(1.0, max(0.0, (box[3] - y) / span_y)),
    ]


def _pixels(box: list[float], size: tuple[int, int]) -> list[int]:
    w, h = size
    return [
        max(0, min(w - 1, round(box[0] * w))),
        max(0, min(h - 1, round(box[1] * h))),
        max(0, min(w - 1, round(box[2] * w))),
        max(0, min(h - 1, round(box[3] * h))),
    ]


def _encode_jpeg_b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=91)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _draw_boxes(img, boxes: list[tuple[str, list[float]]], *, outline: str = "lime", labels: bool = False):
    from PIL import ImageDraw

    draw = ImageDraw.Draw(img)
    for idx, (_, box) in enumerate(boxes, 1):
        coords = _pixels(box, img.size)
        if coords[2] <= coords[0]:
            coords[2] = min(img.size[0] - 1, coords[0] + 1)
        if coords[3] <= coords[1]:
            coords[3] = min(img.size[1] - 1, coords[1] + 1)
        draw.rectangle(coords, outline=outline, width=2)
        if labels:
            draw.text((coords[0], coords[1]), str(idx), fill="white", stroke_width=1, stroke_fill="black")
    return img


def _zoom_crop(source, region: tuple[int, int, int, int], minimum: int):
    from PIL import Image

    crop = source.crop(region)
    scale = max(1.0, minimum / max(crop.size))
    if scale > 1.0:
        crop = crop.resize(tuple(max(1, round(n * scale)) for n in crop.size), Image.Resampling.LANCZOS)
    return crop


def _build_review_payload(source, track: dict, frame: int) -> tuple[str, str, str]:
    from PIL import Image

    proposal = next(b["box"] for b in track["boxes"] if b["frame"] == frame)
    bounds = _window([proposal], margin=1.0)
    region = _pixel_window(bounds, source.size)
    actual = [region[0] / source.size[0], region[1] / source.size[1], region[2] / source.size[0], region[3] / source.size[1]]

    full = source.copy()
    full.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    _draw_boxes(full, [("", proposal)], outline="lime", labels=False)

    zoom = _zoom_crop(source, region, 448)
    _draw_boxes(zoom, [("", _local_box(proposal, actual))], outline="lime", labels=False)

    boxes = {row["frame"]: _quantize(row["box"]) for row in track["boxes"]}
    prompt = (
        f"Review {track['id']}, proposed class {track['class']}. Image 1 shows full keyframe {frame} "
        "with the proposal outlined. Image 2 zooms into the same scene and proposal. "
        f"Current full-frame XYXY boxes by keyframe: {json.dumps(boxes)}. Judge the proposal on the shown keyframe. "
        'Return JSON only: {"decision":"keep"} if the box is adequate, '
        '{"decision":"remove"} if no part of a person, vehicle (including a parked car), or bike is inside the box, '
        f'or {{"decision":"fix_box","frame":{frame},"box":[xmin,ymin,xmax,ymax]}} if the box needs correcting. '
        f"Box the whole visible object on the full frame. {COORDINATES}"
    )
    return prompt, _encode_jpeg_b64(full), _encode_jpeg_b64(zoom)


def _build_search_turn1(source, tile_bounds: list[float], frame_proposals: list[tuple[str, list[float]]]) -> tuple[str, str]:
    from PIL import Image

    full = source.copy()
    full.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    _draw_boxes(full, frame_proposals, outline="lime", labels=False)
    _draw_boxes(full, [("", tile_bounds)], outline="cyan", labels=False)
    prompt = (
        "Green boxes are existing proposals. Look for unboxed people, vehicles (including parked cars), "
        "and bikes in the cyan search window. Call zoom once to inspect a promising area. "
        "The crop can cross the outline to see complete objects. "
        'Return only a JSON list of {"decision":"add","class":"person|vehicle|bike","box":[x1,y1,x2,y2]}. '
        f"{COORDINATES} Return [] if nothing is missing."
    )
    return prompt, _encode_jpeg_b64(full)


def _build_search_turn2(source, crop_bounds: list[float], frame_proposals: list[tuple[str, list[float]]]) -> tuple[str, str, list[float]]:
    region = _pixel_window(crop_bounds, source.size)
    actual = [
        region[0] / source.size[0],
        region[1] / source.size[1],
        region[2] / source.size[0],
        region[3] / source.size[1],
    ]
    visible = [(cls, box) for cls, box in frame_proposals if _overlaps(box, actual)]
    zoom = _zoom_crop(source, region, 896)
    _draw_boxes(zoom, [(cls, _local_box(box, actual)) for cls, box in visible], outline="lime", labels=True)
    numbered = [[idx, cls, _quantize(box)] for idx, (cls, box) in enumerate(visible, 1)]
    text = (
        f"Crop XYXY in source-frame pixels: {json.dumps(list(region))}. "
        f"Numbered proposals [number, class, full-frame XYXY]: {json.dumps(numbered)}"
    )
    return text, _encode_jpeg_b64(zoom), actual


def _parse_json_relaxed(text: str | None) -> Any:
    if not text:
        return None
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        pass
    for pat in (r"\[.*\]", r"\{.*\}"):
        m = re.search(pat, s, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None


def _apply_reviews(draft_tracks: list[dict], review_rows: list[dict]) -> list[dict]:
    by_tid: dict[str, list[tuple[int, Any]]] = defaultdict(list)
    for r in review_rows:
        by_tid[r["key"][0]].append((int(r["key"][1]), _parse_json_relaxed(r["content"])))
    kept = []
    for t in draft_tracks:
        revs = by_tid.get(t["id"], [])
        if revs and all(isinstance(d, dict) and d.get("decision") == "remove" for _, d in revs):
            continue
        fixes: dict[int, list[float]] = {}
        for f, d in revs:
            if isinstance(d, dict) and d.get("decision") == "fix_box":
                box = d.get("box")
                if isinstance(box, list) and len(box) == 4:
                    try:
                        norm = [max(0.0, min(1.0, float(v) / 1000.0)) for v in box]
                        if norm[0] < norm[2] and norm[1] < norm[3]:
                            fixes[int(d.get("frame", f))] = norm
                    except Exception:
                        pass
        new_boxes = []
        for b in t["boxes"]:
            nb = dict(b)
            if b["frame"] in fixes:
                nb["box"] = fixes[b["frame"]]
            new_boxes.append(nb)
        kept.append({"id": t["id"], "class": t["class"], "boxes": new_boxes})
    return kept


def _extract_zoom_bounds(msg: dict, fallback: list[float]) -> tuple[list[float], str, dict | None]:
    tool_calls = msg.get("tool_calls") or []
    if tool_calls:
        tc = tool_calls[0]
        call_id = tc.get("id") or "call_zoom"
        raw_args = tc.get("function", {}).get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            x1, y1, x2, y2 = (float(args[k]) / 1000.0 for k in ("x1", "y1", "x2", "y2"))
            x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
            x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
            if x2 - x1 >= 0.02 and y2 - y1 >= 0.02:
                return [x1, y1, x2, y2], call_id, tc
        except Exception:
            pass
        return fallback, call_id, tc
    # Fallback: parse <function=zoom> XML if tool parser missed it
    content = msg.get("content") or ""
    nums = {}
    for k in ("x1", "y1", "x2", "y2"):
        m = re.search(rf"<parameter={k}>\s*(\d+)", content)
        if m:
            nums[k] = float(m.group(1)) / 1000.0
    if len(nums) == 4 and nums["x2"] - nums["x1"] >= 0.02 and nums["y2"] - nums["y1"] >= 0.02:
        tc = {
            "id": "call_zoom",
            "type": "function",
            "function": {"name": "zoom", "arguments": json.dumps({k: round(v * 1000) for k, v in nums.items()})},
        }
        return [nums["x1"], nums["y1"], nums["x2"], nums["y2"]], "call_zoom", tc
    return fallback, "call_zoom", None


@app.function(
    image=vllm_image,
    volumes={str(ROOT): volume},
    gpu="H200:1",
    cpu=8,
    memory=32768,
    timeout=3600,
)
def eval_shard(
    shard_idx: int,
    num_shards: int = 4,
    concurrency: int = 24,
    force: bool = False,
    ckpt_subpath: str = "nemotron-stage2-v1-ckpt/checkpoint-658",
    out_subpath: str = "nemotron-stage2-meva-eval-v1",
) -> dict:
    import httpx
    from PIL import Image

    ckpt_path = ROOT / ckpt_subpath
    out_root = ROOT / out_subpath
    out_dir = out_root / f"shard-0{shard_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_marker = out_dir / "usage.json"
    if done_marker.exists() and not force:
        print(f"[shard {shard_idx}] already complete, skipping", flush=True)
        return json.loads(done_marker.read_text())

    sample_cids = json.loads((VAL_ROOT / "sample.json").read_text())["clips"]
    eval_keys = json.loads((VAL_ROOT / "eval_keys.json").read_text())
    shared_tracks_all = json.loads(SHARED_TRACKS_PATH.read_text())["tracks"]

    # Deterministic strided shard split
    shard_cids = [cid for i, cid in enumerate(sample_cids) if i % num_shards == shard_idx]
    print(f"[shard {shard_idx}] assigned {len(shard_cids)} clips | ckpt={ckpt_path}", flush=True)

    # Start vLLM server (log to file to avoid 64KB subprocess.PIPE deadlock)
    vllm_bin = shutil.which("vllm") or "/usr/local/bin/vllm"
    vllm_log_path = Path(f"/tmp/vllm_shard_{shard_idx}.log")
    vllm_log_file = vllm_log_path.open("w")
    t_start = time.time()
    proc = subprocess.Popen(
        [
            vllm_bin,
            "serve",
            str(ckpt_path),
            "--trust-remote-code",
            "--mamba-ssm-cache-dtype",
            "float32",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "8192",
            "--gpu-memory-utilization",
            "0.90",
            "--limit-mm-per-prompt",
            '{"image": 4}',
            "--tool-call-parser",
            "qwen3_coder",
            "--enable-auto-tool-choice",
            "--port",
            "8000",
        ],
        stdout=vllm_log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.time() + 600
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            vllm_log_file.flush()
            out = vllm_log_path.read_text()
            raise RuntimeError(f"vLLM exited early (rc={proc.returncode}):\n{out[-3000:]}")
        try:
            r = httpx.get("http://127.0.0.1:8000/health", timeout=2.0)
            if r.status_code == 200:
                ready = True
                break
        except Exception:
            time.sleep(2)
    if not ready:
        proc.terminate()
        vllm_log_file.flush()
        raise RuntimeError(f"vLLM startup timeout:\n{vllm_log_path.read_text()[-2000:]}")
    t_ready = time.time() - t_start
    print(f"[shard {shard_idx}] vLLM ready in {t_ready:.1f}s", flush=True)

    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0, "errors": 0}
    model_id = str(ckpt_path)

    async def post_chat(client: httpx.AsyncClient, payload: dict) -> dict:
        payload = {
            "model": model_id,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
            **payload,
        }
        for attempt in range(3):
            try:
                resp = await client.post("http://127.0.0.1:8000/v1/chat/completions", json=payload, timeout=120.0)
                if resp.status_code == 200:
                    data = resp.json()
                    u = data.get("usage") or {}
                    usage_totals["prompt_tokens"] += u.get("prompt_tokens", 0)
                    usage_totals["completion_tokens"] += u.get("completion_tokens", 0)
                    usage_totals["requests"] += 1
                    return data["choices"][0]["message"]
                if attempt == 2:
                    usage_totals["errors"] += 1
                    print(f"[shard {shard_idx}] HTTP {resp.status_code}: {resp.text[:300]}", flush=True)
                    return {"content": ""}
            except Exception as e:
                if attempt == 2:
                    usage_totals["errors"] += 1
                    print(f"[shard {shard_idx}] req error: {type(e).__name__}: {e}", flush=True)
                    return {"content": ""}
            await asyncio.sleep(1.0 * (attempt + 1))
        return {"content": ""}

    async def run_all():
        sem = asyncio.Semaphore(concurrency)
        limits = httpx.Limits(max_connections=concurrency + 8, max_keepalive_connections=concurrency + 8)
        async with httpx.AsyncClient(limits=limits) as client:
            review_out: list[dict] = []
            own_sel_out: list[dict] = []
            shared_sel_out: list[dict] = []
            shared_forced_out: list[dict] = []
            own_post_review_tracks: dict[str, list[dict]] = {}

            for clip_idx, cid in enumerate(shard_cids):
                t_clip = time.time()
                cdir = VAL_ROOT / cid
                draft_tracks = json.loads((cdir / "draft.json").read_text())
                draft_by_id = {t["id"]: t for t in draft_tracks}
                frames = {f: Image.open(cdir / f"{f}.jpg").convert("RGB") for f in range(8)}

                # 1) REVIEW PASS (exact same keys as Qwen)
                rev_keys = eval_keys["review_keys"][cid]

                async def do_review(key):
                    tid, frame = key[0], int(key[1])
                    prompt, b64_full, b64_zoom = _build_review_payload(frames[frame], draft_by_id[tid], frame)
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": b64_full}},
                                {"type": "image_url", "image_url": {"url": b64_zoom}},
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ]
                    async with sem:
                        msg = await post_chat(client, {"messages": messages, "max_tokens": 128})
                    return {"clip": cid, "key": [tid, frame], "content": (msg.get("content") or "").strip()}

                clip_revs = await asyncio.gather(*(do_review(k) for k in rev_keys))
                review_out.extend(clip_revs)
                own_tracks = _apply_reviews(draft_tracks, clip_revs)
                own_post_review_tracks[cid] = own_tracks

                # Helper to index proposals by frame
                def props_by_frame(tracks: list[dict]) -> dict[int, list[tuple[str, list[float]]]]:
                    by_f: dict[int, list[tuple[str, list[float]]]] = defaultdict(list)
                    for t in tracks:
                        for b in t["boxes"]:
                            by_f[int(b["frame"])].append((t["class"], b["box"]))
                    return by_f

                own_props = props_by_frame(own_tracks)
                shared_props = props_by_frame(shared_tracks_all[cid])
                srch_keys = eval_keys["search_keys"][cid]

                # 2) SELECTED-CROP 2-TURN ZOOM SEARCH helper
                async def do_selected_search(key, frame_props_map):
                    frame, tile = int(key[0]), key[1]
                    src = frames[frame]
                    fprops = frame_props_map[frame]
                    p1, b64_full = _build_search_turn1(src, tile, fprops)
                    m1 = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": b64_full}},
                                {"type": "text", "text": p1},
                            ],
                        }
                    ]
                    async with sem:
                        msg1 = await post_chat(
                            client,
                            {"messages": m1, "tools": [ZOOM_TOOL], "tool_choice": "auto", "max_tokens": 128},
                        )
                    crop_bounds, call_id, tc = _extract_zoom_bounds(msg1, tile)
                    if tc is None:
                        # Model answered directly without calling zoom
                        return {
                            "clip": cid,
                            "key": [frame, tile],
                            "crop_bounds": tile,
                            "content": (msg1.get("content") or "[]").strip(),
                            "direct": True,
                        }
                    t2_text, b64_crop, actual_bounds = _build_search_turn2(src, crop_bounds, fprops)
                    m2 = [
                        *m1,
                        {"role": "assistant", "content": None, "tool_calls": [tc]},
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": [
                                {"type": "text", "text": t2_text},
                                {"type": "image_url", "image_url": {"url": b64_crop}},
                            ],
                        },
                    ]
                    async with sem:
                        msg2 = await post_chat(
                            client,
                            {"messages": m2, "tools": [ZOOM_TOOL], "max_tokens": 256},
                        )
                    return {
                        "clip": cid,
                        "key": [frame, tile],
                        "crop_bounds": actual_bounds,
                        "content": (msg2.get("content") or "[]").strip(),
                        "direct": False,
                    }

                # 3) FORCED-TILE 1-TURN SEARCH helper (using synthetic zoom tool call = exact tile)
                async def do_forced_search(key, frame_props_map):
                    frame, tile = int(key[0]), key[1]
                    src = frames[frame]
                    fprops = frame_props_map[frame]
                    p1, b64_full = _build_search_turn1(src, tile, fprops)
                    qtile = _quantize(tile)
                    tc = {
                        "id": "call_zoom",
                        "type": "function",
                        "function": {
                            "name": "zoom",
                            "arguments": json.dumps({"x1": qtile[0], "y1": qtile[1], "x2": qtile[2], "y2": qtile[3]}),
                        },
                    }
                    t2_text, b64_crop, actual_bounds = _build_search_turn2(src, tile, fprops)
                    m2 = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": b64_full}},
                                {"type": "text", "text": p1},
                            ],
                        },
                        {"role": "assistant", "content": None, "tool_calls": [tc]},
                        {
                            "role": "tool",
                            "tool_call_id": "call_zoom",
                            "content": [
                                {"type": "text", "text": t2_text},
                                {"type": "image_url", "image_url": {"url": b64_crop}},
                            ],
                        },
                    ]
                    async with sem:
                        msg2 = await post_chat(
                            client,
                            {"messages": m2, "tools": [ZOOM_TOOL], "max_tokens": 256},
                        )
                    return {
                        "clip": cid,
                        "key": [frame, tile],
                        "crop_bounds": actual_bounds,
                        "content": (msg2.get("content") or "[]").strip(),
                    }

                clip_own_sel, clip_sh_sel, clip_sh_forced = await asyncio.gather(
                    asyncio.gather(*(do_selected_search(k, own_props) for k in srch_keys)),
                    asyncio.gather(*(do_selected_search(k, shared_props) for k in srch_keys)),
                    asyncio.gather(*(do_forced_search(k, shared_props) for k in srch_keys)),
                )
                own_sel_out.extend(clip_own_sel)
                shared_sel_out.extend(clip_sh_sel)
                shared_forced_out.extend(clip_sh_forced)

                for im in frames.values():
                    im.close()

                if clip_idx == 0 or (clip_idx + 1) % 5 == 0 or clip_idx + 1 == len(shard_cids):
                    dt = time.time() - t_clip
                    print(
                        f"[shard {shard_idx}] clip {clip_idx+1}/{len(shard_cids)} ({cid}) "
                        f"revs={len(clip_revs)} kept={len(own_tracks)}/{len(draft_tracks)} "
                        f"dt={dt:.1f}s reqs={usage_totals['requests']} errs={usage_totals['errors']}",
                        flush=True,
                    )
                    if clip_idx == 0:
                        print(f"[shard {shard_idx}] sample rev[0]: {clip_revs[0]['content'][:120]}", flush=True)
                        print(f"[shard {shard_idx}] sample own_sel[0]: {clip_own_sel[0]}", flush=True)
                        print(f"[shard {shard_idx}] sample sh_forced[0]: {clip_sh_forced[0]}", flush=True)

            return review_out, own_sel_out, shared_sel_out, shared_forced_out, own_post_review_tracks

    try:
        review_out, own_sel_out, shared_sel_out, shared_forced_out, own_post_review = asyncio.run(run_all())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()

    def write_jsonl(path: Path, rows: list[dict]):
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    write_jsonl(out_dir / "review.jsonl", review_out)
    write_jsonl(out_dir / "own-selected-search.jsonl", own_sel_out)
    write_jsonl(out_dir / "shared-selected-search.jsonl", shared_sel_out)
    write_jsonl(out_dir / "shared-forced-search.jsonl", shared_forced_out)
    (out_dir / "own-post-review-tracks.json").write_text(json.dumps(own_post_review))

    wall_s = time.time() - t_start
    usage = {
        "shard_idx": shard_idx,
        "clips": len(shard_cids),
        "vllm_startup_s": round(t_ready, 1),
        "wall_seconds": round(wall_s, 1),
        **usage_totals,
    }
    done_marker.write_text(json.dumps(usage, indent=2))
    volume.commit()
    print(f"[shard {shard_idx}] DONE in {wall_s:.1f}s | {usage}", flush=True)
    return usage


@app.function(image=cpu_image, volumes={str(ROOT): volume}, cpu=4, memory=16384, timeout=300)
def score_all(
    metrics_py: str,
    num_shards: int = 4,
    ckpt_subpath: str = "nemotron-stage2-v1-ckpt/checkpoint-658",
    out_subpath: str = "nemotron-stage2-meva-eval-v1",
    label_prefix: str = "Nemotron Stage 2",
) -> dict:
    import sys

    volume.reload()
    ckpt_path = ROOT / ckpt_subpath
    out_root = ROOT / out_subpath
    mod_dir = Path("/tmp/score_mods/alive_labeler")
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / "__init__.py").write_text("")
    (mod_dir / "metrics.py").write_text(metrics_py)
    sys.path.insert(0, "/tmp/score_mods")

    from alive_labeler.metrics import iou, score

    gt = json.loads((VAL_ROOT / "gt_tracks.json").read_text())
    shared_tracks = json.loads(SHARED_TRACKS_PATH.read_text())["tracks"]

    own_post_review: dict[str, list[dict]] = {}
    own_sel_rows: dict[str, list[dict]] = defaultdict(list)
    sh_sel_rows: dict[str, list[dict]] = defaultdict(list)
    sh_forced_rows: dict[str, list[dict]] = defaultdict(list)
    shard_usages = []

    for sh in range(num_shards):
        sdir = out_root / f"shard-0{sh}"
        shard_usages.append(json.loads((sdir / "usage.json").read_text()))
        own_post_review.update(json.loads((sdir / "own-post-review-tracks.json").read_text()))
        for line in (sdir / "own-selected-search.jsonl").read_text().splitlines():
            r = json.loads(line)
            own_sel_rows[r["clip"]].append(r)
        for line in (sdir / "shared-selected-search.jsonl").read_text().splitlines():
            r = json.loads(line)
            sh_sel_rows[r["clip"]].append(r)
        for line in (sdir / "shared-forced-search.jsonl").read_text().splitlines():
            r = json.loads(line)
            sh_forced_rows[r["clip"]].append(r)

    def apply_adds(base_tracks: dict[str, list[dict]], search_by_clip: dict[str, list[dict]]) -> tuple[dict, dict]:
        out = {}
        stats = {"windows": 0, "added_boxes": 0, "parse_errors": 0, "direct_no_zoom": 0}
        for cid, tracks in base_tracks.items():
            kept = [dict(t) for t in tracks]
            existing_by_fc = defaultdict(list)
            for t in kept:
                for b in t["boxes"]:
                    existing_by_fc[(b["frame"], t["class"])].append(b["box"])
            add_idx = 0
            for r in search_by_clip[cid]:
                stats["windows"] += 1
                if r.get("direct"):
                    stats["direct_no_zoom"] += 1
                frame = int(r["key"][0])
                items = _parse_json_relaxed(r["content"])
                if not isinstance(items, list):
                    stats["parse_errors"] += 1
                    continue
                for item in items:
                    if not isinstance(item, dict) or item.get("decision") != "add":
                        continue
                    cls = item.get("class")
                    box = item.get("box")
                    if cls not in CLASSES or not isinstance(box, list) or len(box) != 4:
                        continue
                    try:
                        norm = [max(0.0, min(1.0, float(v) / 1000.0)) for v in box]
                    except Exception:
                        continue
                    if norm[0] >= norm[2] or norm[1] >= norm[3]:
                        continue
                    if any(iou(norm, ex) >= 0.5 for ex in existing_by_fc[(frame, cls)]):
                        continue
                    add_idx += 1
                    stats["added_boxes"] += 1
                    existing_by_fc[(frame, cls)].append(norm)
                    kept.append({"id": f"A{add_idx}", "class": cls, "boxes": [{"frame": frame, "box": norm, "score": 1.0}]})
            out[cid] = kept
        return out, stats

    own_sel_tracks, own_sel_stats = apply_adds(own_post_review, own_sel_rows)
    sh_sel_tracks, sh_sel_stats = apply_adds(shared_tracks, sh_sel_rows)
    sh_forced_tracks, sh_forced_stats = apply_adds(shared_tracks, sh_forced_rows)

    arms = [
        (f"{label_prefix} (own review only)", own_post_review, {}),
        (f"{label_prefix} (own review + zoom)", own_sel_tracks, own_sel_stats),
        (f"{label_prefix} + selected crop (shared review)", sh_sel_tracks, sh_sel_stats),
        (f"{label_prefix} + forced tile (shared review)", sh_forced_tracks, sh_forced_stats),
    ]
    results = {}
    for name, preds, stats in arms:
        s_strict = score(gt, preds, CLASSES, 0.85, ignore_stationary=False)
        s_stat = score(gt, preds, CLASSES, 0.85, ignore_stationary=True)
        results[name] = {
            "recall": round(s_strict["recall"] * 100, 2),
            "strict_map50": round(s_strict["map_at_0_5"] * 100, 2),
            "stationary_ignore_map50": round(s_stat["map_at_0_5"] * 100, 2),
            "idf1": round(s_strict["idf1"] * 100, 2),
            "precision": round(s_strict["precision"] * 100, 2),
            "ap50_by_class_strict": {k: round(v * 100, 2) for k, v in s_strict["ap_at_0_5_by_class"].items()},
            "ap50_by_class_stat": {k: round(v * 100, 2) for k, v in s_stat["ap_at_0_5_by_class"].items()},
            "stats": stats,
        }
        print(
            f"{name:50s} | recall={s_strict['recall']*100:5.1f}% | "
            f"strict_mAP50={s_strict['map_at_0_5']*100:5.1f}% | "
            f"stat_mAP50={s_stat['map_at_0_5']*100:5.1f}% | "
            f"IDF1={s_strict['idf1']*100:5.1f}% | stats={stats}",
            flush=True,
        )

    total_gpu_s = sum(u["wall_seconds"] for u in shard_usages)
    summary = {
        "clips": len(gt),
        "keyframes": len(gt) * 8,
        "checkpoint": str(ckpt_path),
        "arms": results,
        "shards": shard_usages,
        "total_gpu_seconds": round(total_gpu_s, 1),
        "estimated_gpu_cost_usd": round(total_gpu_s * 0.001386, 2),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return summary


@app.local_entrypoint()
def main(
    num_shards: int = 4,
    concurrency: int = 24,
    force: bool = False,
    ckpt_subpath: str = "nemotron-stage2-v1-ckpt/checkpoint-658",
    out_subpath: str = "nemotron-stage2-meva-eval-v1",
    label_prefix: str = "Nemotron Stage 2",
):
    repo = "/home/ubuntu/repos/halo-private"
    metrics_py = subprocess.check_output(["git", "show", "origin/work:alive_labeler/metrics.py"], cwd=repo, text=True)
    handles = [
        eval_shard.spawn(
            i,
            num_shards=num_shards,
            concurrency=concurrency,
            force=force,
            ckpt_subpath=ckpt_subpath,
            out_subpath=out_subpath,
        )
        for i in range(num_shards)
    ]
    usages = [h.get() for h in handles]
    print("All shards finished:", json.dumps(usages, indent=2))
    summary = score_all.remote(
        metrics_py,
        num_shards=num_shards,
        ckpt_subpath=ckpt_subpath,
        out_subpath=out_subpath,
        label_prefix=label_prefix,
    )
    print("\n=== FINAL SUMMARY ===")
    print(json.dumps(summary, indent=2))
