"""End-to-end exhaustive hand-labelled MEVA benchmark (196 frames: 80 val + 116 held-out test).

Prepares the 19 hand-labelled clips not already in /mnt/halo/meva-validation-inputs
(1 validation clip + 18 held-out test-camera clips), runs Base Qwen3-VL-4B, Qwen Zoom LoRA,
Nemotron Stage 1, and Nemotron Stage 2 in parallel via vLLM, and scores all 196 frames
against the exhaustive hand-labelled COCO ground truth.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import os
import re
import subprocess
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import modal

VOLUME_NAME = "halo-meva-fullframe-smoke-v1"
ROOT = Path("/mnt/halo")
HL_ROOT = ROOT / "hand-labelled-meva-v1"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
CPU_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
CLASSES = ("person", "vehicle", "bike")
VAL_CAMERAS = frozenset({"G340", "G421", "G479", "G638"})
TEST_CAMERAS = frozenset({"G301", "G326", "G330", "G331", "G424", "G506"})

COORDINATES = "Use integer XYXY coordinates from 0 to 1000 relative to the full frame, not the zoom."
REVIEW_JSON = (
    'Return JSON only: {"decision":"keep"} if the box is adequate, '
    '{"decision":"remove"} if no part of a person, vehicle (including a parked car), or bike is inside the box, '
    'or {"decision":"fix_box","frame":FRAME,"box":[xmin,ymin,xmax,ymax]} if the box needs correcting. '
    "Box the whole visible object on the full frame."
)
ZOOM_TOOL = {
    "type": "function",
    "function": {
        "name": "zoom",
        "description": (
            "Inspect one full-frame region at higher resolution before deciding whether any objects are missing."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "x1": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y1": {"type": "integer", "minimum": 0, "maximum": 1000},
                "x2": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y2": {"type": "integer", "minimum": 0, "maximum": 1000},
            },
            "required": ["x1", "y1", "x2", "y2"],
        },
    },
}

app = modal.App("hand-labelled-meva-benchmark")
volume = modal.Volume.from_name(VOLUME_NAME)

prep_image = (
    modal.Image.from_registry(CPU_IMAGE, add_python=None)
    .apt_install("ffmpeg")
    .pip_install("scipy", "pyyaml", "supervision==0.25.1")
    .entrypoint([])
)

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .pip_install("modal", "pillow", "httpx")
    .entrypoint([])
)

cpu_image = (
    modal.Image.from_registry(CPU_IMAGE, add_python=None)
    .pip_install("scipy")
    .entrypoint([])
)


# ---------------------------------------------------------------------------
# Shared geometry, rendering, and parsing helpers
# ---------------------------------------------------------------------------

def box_iou(a: list[float], b: list[float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    iw = max(0.0, x1 - x0)
    ih = max(0.0, y1 - y0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, ua + ub - inter)


def _quantize(box: list[float]) -> list[int]:
    return [round(v * 1000) for v in box]


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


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
    img.convert("RGB").save(buf, format="JPEG", quality=91)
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

    proposal = next(b["box"] for b in track["boxes"] if int(b["frame"]) == frame)
    bounds = _window([proposal], margin=1.0)
    region = _pixel_window(bounds, source.size)
    actual = [region[0] / source.size[0], region[1] / source.size[1], region[2] / source.size[0], region[3] / source.size[1]]

    full = source.copy()
    full.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    _draw_boxes(full, [("", proposal)], outline="lime", labels=False)

    zoom = _zoom_crop(source, region, 448)
    _draw_boxes(zoom, [("", _local_box(proposal, actual))], outline="lime", labels=False)

    boxes = {int(row["frame"]): _quantize(row["box"]) for row in track["boxes"]}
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


def _build_search_turn2(source, crop_bounds: list[float], frame_proposals: list[tuple[str, list[float]]]) -> tuple[str, str]:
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
    return text, _encode_jpeg_b64(zoom)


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


def _extract_zoom_args(msg: dict) -> list[float] | None:
    tcs = msg.get("tool_calls") or []
    for tc in tcs:
        fn = tc.get("function") or {}
        if fn.get("name") == "zoom":
            args = fn.get("arguments")
            if isinstance(args, str):
                args = _parse_json_relaxed(args)
            if isinstance(args, dict) and all(k in args for k in ("x1", "y1", "x2", "y2")):
                try:
                    x1, y1, x2, y2 = [float(args[k]) / 1000.0 for k in ("x1", "y1", "x2", "y2")]
                    x1, x2 = _clamp01(min(x1, x2)), _clamp01(max(x1, x2))
                    y1, y2 = _clamp01(min(y1, y2)), _clamp01(max(y1, y2))
                    if x2 - x1 >= 0.02 and y2 - y1 >= 0.02:
                        return [x1, y1, x2, y2]
                except Exception:
                    pass
    content = msg.get("content") or ""
    if "zoom" in content:
        m = re.search(r"\{[^{}]*\"x1\"[^{}]*\}", content)
        if m:
            args = _parse_json_relaxed(m.group(0))
            if isinstance(args, dict) and all(k in args for k in ("x1", "y1", "x2", "y2")):
                try:
                    x1, y1, x2, y2 = [float(args[k]) / 1000.0 for k in ("x1", "y1", "x2", "y2")]
                    x1, x2 = _clamp01(min(x1, x2)), _clamp01(max(x1, x2))
                    y1, y2 = _clamp01(min(y1, y2)), _clamp01(max(y1, y2))
                    if x2 - x1 >= 0.02 and y2 - y1 >= 0.02:
                        return [x1, y1, x2, y2]
                except Exception:
                    pass
    return None


def _sample_review_frames(track: dict) -> list[int]:
    frames = sorted({int(b["frame"]) for b in track["boxes"]})
    if len(frames) <= 3:
        return frames
    return [frames[0], frames[len(frames) // 2], frames[-1]]


def _search_windows_for_image(w: int, h: int) -> list[list[float]]:
    # Standard 2x2 overlapping tiles matching tile_sweep.regions(w, h, 4)
    # 0.15 overlap -> 0.575 width/height tiles
    return [
        [0.0, 0.0, 0.575, 0.575],
        [0.425, 0.0, 1.0, 0.575],
        [0.0, 0.425, 0.575, 1.0],
        [0.425, 0.425, 1.0, 1.0],
    ]


def _apply_reviews(draft_tracks: list[dict], review_records: list[dict], apply_fix: bool = True) -> list[dict]:
    by_track: dict[str, list[tuple[int, Any]]] = defaultdict(list)
    for r in review_records:
        tid, frame = r["key"][0], int(r["key"][1])
        by_track[tid].append((frame, _parse_json_relaxed(r.get("content"))))
    kept = []
    for t in draft_tracks:
        tid = t["id"]
        recs = by_track.get(tid, [])
        if recs and all(isinstance(d, dict) and d.get("decision") == "remove" for _, d in recs):
            continue
        fixes: dict[int, list[float]] = {}
        if apply_fix:
            for frame, d in recs:
                if isinstance(d, dict) and d.get("decision") == "fix_box":
                    box = d.get("box")
                    f = d.get("frame", frame)
                    if isinstance(box, list) and len(box) == 4:
                        try:
                            norm = [_clamp01(float(v) / 1000.0) for v in box]
                            if norm[0] < norm[2] and norm[1] < norm[3]:
                                fixes[int(f)] = norm
                        except Exception:
                            pass
        new_boxes = []
        for b in t["boxes"]:
            nb = dict(b)
            if int(b["frame"]) in fixes:
                nb["box"] = fixes[int(b["frame"])]
            new_boxes.append(nb)
        kept.append({"id": tid, "class": t["class"], "boxes": new_boxes})
    return kept


def _apply_adds(base_tracks: list[dict], search_records: list[dict], add_score: float = 0.25) -> list[dict]:
    kept = [dict(t) for t in base_tracks]
    existing = defaultdict(list)
    for t in kept:
        for b in t["boxes"]:
            existing[(int(b["frame"]), t["class"])].append(b["box"])
    idx = 0
    for r in search_records:
        kf = int(r["key"][0])
        items = _parse_json_relaxed(r.get("content"))
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict) or item.get("decision") != "add":
                continue
            cls = item.get("class")
            box = item.get("box")
            if cls not in CLASSES or not isinstance(box, list) or len(box) != 4:
                continue
            try:
                b = [_clamp01(float(v) / 1000.0) for v in box]
            except Exception:
                continue
            if b[0] >= b[2] or b[1] >= b[3]:
                continue
            if any(box_iou(b, ex) >= 0.50 for ex in existing[(kf, cls)]):
                continue
            idx += 1
            existing[(kf, cls)].append(b)
            kept.append({"id": f"A{idx}", "class": cls, "boxes": [{"frame": kf, "box": b, "score": add_score}]})
    return kept


# ---------------------------------------------------------------------------
# Step 1: Prepare the 19 missing clips (download + extract keyframes + RT-DETR)
# ---------------------------------------------------------------------------

@app.function(image=prep_image, gpu="L4", volumes={str(ROOT): volume}, cpu=4, memory=16384, timeout=1800)
def prep_missing_clips(work_tar_bytes: bytes, missing_clips: list[str], force: bool = False) -> dict:
    import sys

    code_dir = Path("/tmp/work_repo")
    code_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(work_tar_bytes), mode="r:gz") as tf:
        tf.extractall(code_dir)
    sys.path.insert(0, str(code_dir))

    from alive_labeler.meva import Source, prepare_pilot
    from alive_labeler.raw_benchmark import tracked
    from alive_labeler.sft_trial import Detector, at_threshold

    inputs_dir = HL_ROOT / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path("/tmp/meva_dl")
    cache_root.mkdir(parents=True, exist_ok=True)

    detector = Detector()
    done = []
    for idx, cid in enumerate(missing_clips, 1):
        cdir = inputs_dir / cid
        if not force and (cdir / "draft.json").exists() and all((cdir / f"{k:06d}.jpg").exists() for k in range(8)):
            print(f"[prep {idx}/{len(missing_clips)}] {cid} cached", flush=True)
            done.append(cid)
            continue
        t0 = time.time()
        clip_out = cache_root / cid
        manifest_path = prepare_pilot(clip_out, stride=15, count=8, sources=(Source(cid),))
        manifest = json.loads(manifest_path.read_text())
        clip = manifest["clips"][0]
        frame_paths = [clip_out / f["file"] for f in clip["frames"]]
        raw = detector(frame_paths)
        linked = tracked(at_threshold(raw, 0.30), len(frame_paths), preserve_unmatched=True)
        tracks = [{**t, "id": f"T{i}"} for i, t in enumerate(linked, start=1)]

        cdir.mkdir(parents=True, exist_ok=True)
        for k, fp in enumerate(frame_paths):
            (cdir / f"{k:06d}.jpg").write_bytes(fp.read_bytes())
        (cdir / "draft.json").write_text(json.dumps(tracks))
        (cdir / "meta.json").write_text(json.dumps({"id": cid, "width": clip["width"], "height": clip["height"]}))
        dt = time.time() - t0
        print(f"[prep {idx}/{len(missing_clips)}] {cid} ({clip['width']}x{clip['height']}) tracks={len(tracks)} dt={dt:.1f}s", flush=True)
        done.append(cid)
        volume.commit()

    return {"prepared": len(done)}


# ---------------------------------------------------------------------------
# Step 2: Run vLLM inference on the 19 missing clips (Nemotron or Qwen)
# ---------------------------------------------------------------------------

async def _run_eval_19_via_vllm(
    clips: list[str],
    model_tag: str,
    vllm_cmd: list[str],
    serve_model_name: str,
    is_nemotron: bool,
    concurrency: int = 16,
    force: bool = False,
) -> dict:
    import httpx
    from PIL import Image

    out_dir = HL_ROOT / "preds_19_v2" / model_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "done.json"
    if not force and summary_path.exists():
        print(f"[{model_tag}] already done, skipping", flush=True)
        return json.loads(summary_path.read_text())

    t_start = time.time()
    vllm_log = Path(f"/tmp/vllm_{model_tag}.log").open("w")
    proc = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=subprocess.STDOUT, text=True)

    base_url = "http://127.0.0.1:8000/v1"
    ready = False
    async with httpx.AsyncClient(timeout=30.0) as hc:
        for _ in range(300):
            if proc.poll() is not None:
                vllm_log.flush()
                tail = Path(f"/tmp/vllm_{model_tag}.log").read_text()[-2500:]
                raise RuntimeError(f"[{model_tag}] vLLM exited early ({proc.returncode}):\n{tail}")
            try:
                r = await hc.get(f"{base_url}/models")
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            await asyncio.sleep(2.0)
    if not ready:
        proc.terminate()
        raise RuntimeError(f"[{model_tag}] vLLM startup timeout")
    startup_s = time.time() - t_start
    print(f"[{model_tag}] vLLM ready in {startup_s:.1f}s", flush=True)

    sem = asyncio.Semaphore(concurrency)
    stats = {"requests": 0, "errors": 0}

    async def chat_req(client: httpx.AsyncClient, messages: list[dict], tools: list[dict] | None = None, max_tokens: int = 256) -> dict:
        payload: dict[str, Any] = {
            "model": serve_model_name,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        if is_nemotron:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if tools is not None:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        async with sem:
            stats["requests"] += 1
            for attempt in range(3):
                try:
                    r = await client.post(f"{base_url}/chat/completions", json=payload)
                    r.raise_for_status()
                    return r.json()["choices"][0]["message"]
                except Exception as e:
                    if attempt == 2:
                        stats["errors"] += 1
                        print(f"[{model_tag}] req error: {type(e).__name__}: {e}", flush=True)
                        return {"content": ""}
                    await asyncio.sleep(1.0 * (attempt + 1))
        return {"content": ""}

    review_path = out_dir / "review.jsonl"
    own_rev_tracks_path = out_dir / "own-post-review-tracks.json"
    own_search_path = out_dir / "own-selected-search.jsonl"

    all_rev_lines: list[str] = []
    all_search_lines: list[str] = []
    own_post_review: dict[str, list[dict]] = {}

    async with httpx.AsyncClient(timeout=180.0) as client:
        for ci, cid in enumerate(clips, 1):
            t_clip = time.time()
            cdir = (
                (HL_ROOT / "inputs" / cid)
                if (HL_ROOT / "inputs" / cid / "draft.json").exists()
                else (ROOT / "meva-validation-inputs" / cid)
            )
            draft_tracks = json.loads((cdir / "draft.json").read_text())
            imgs = {
                k: Image.open(
                    (cdir / f"{k:06d}.jpg") if (cdir / f"{k:06d}.jpg").exists() else (cdir / f"{k}.jpg")
                ).convert("RGB")
                for k in range(8)
            }
            w, h = imgs[0].size

            # 1. Review all draft tracks (up to 3 sampled keyframes per track)
            async def do_rev(track: dict, kf: int) -> dict:
                prompt, full_b64, zoom_b64 = _build_review_payload(imgs[kf], track, kf)
                msgs = [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": full_b64}},
                        {"type": "image_url", "image_url": {"url": zoom_b64}},
                        {"type": "text", "text": prompt},
                    ],
                }]
                msg = await chat_req(client, msgs, tools=None, max_tokens=192)
                return {"clip": cid, "key": [track["id"], kf], "content": msg.get("content") or ""}

            rev_tasks = [do_rev(t, kf) for t in draft_tracks for kf in _sample_review_frames(t)]
            rev_results = await asyncio.gather(*rev_tasks) if rev_tasks else []
            for r in rev_results:
                all_rev_lines.append(json.dumps(r))
            kept_tracks = _apply_reviews(draft_tracks, rev_results, apply_fix=True)
            own_post_review[cid] = kept_tracks

            # 2. Zoom search on 8 keyframes x 4 windows
            existing_by_kf: dict[int, list[tuple[str, list[float]]]] = defaultdict(list)
            for t in kept_tracks:
                for b in t["boxes"]:
                    existing_by_kf[int(b["frame"])].append((t["class"], b["box"]))
            windows = _search_windows_for_image(w, h)

            async def do_search(kf: int, win: list[float]) -> dict:
                ex = existing_by_kf[kf]
                p1, full_b64 = _build_search_turn1(imgs[kf], win, ex)
                u1 = {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": full_b64}},
                        {"type": "text", "text": p1},
                    ],
                }
                m1 = await chat_req(client, [u1], tools=[ZOOM_TOOL], max_tokens=192)
                crop_bounds = _extract_zoom_args(m1)
                if crop_bounds is None:
                    return {"clip": cid, "key": [kf, win], "crop_bounds": None, "content": m1.get("content") or "", "direct": True}
                t2_text, zoom_b64 = _build_search_turn2(imgs[kf], crop_bounds, ex)
                tc_id = (m1.get("tool_calls") or [{}])[0].get("id") or "call_zoom_1"
                a1 = {
                    "role": "assistant",
                    "content": m1.get("content") or "",
                    "tool_calls": [{
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": "zoom",
                            "arguments": json.dumps({
                                "x1": round(crop_bounds[0] * 1000),
                                "y1": round(crop_bounds[1] * 1000),
                                "x2": round(crop_bounds[2] * 1000),
                                "y2": round(crop_bounds[3] * 1000),
                            }),
                        },
                    }],
                }
                t1 = {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": "zoom",
                    "content": [
                        {"type": "image_url", "image_url": {"url": zoom_b64}},
                        {"type": "text", "text": t2_text},
                    ],
                }
                m2 = await chat_req(client, [u1, a1, t1], tools=[ZOOM_TOOL], max_tokens=384)
                return {"clip": cid, "key": [kf, win], "crop_bounds": crop_bounds, "content": m2.get("content") or "", "direct": False}

            search_tasks = [do_search(kf, win) for kf in range(8) for win in windows]
            search_results = await asyncio.gather(*search_tasks)
            for r in search_results:
                all_search_lines.append(json.dumps(r))

            if ci in (1, 5, 10, 15, len(clips)):
                print(
                    f"[{model_tag}] clip {ci}/{len(clips)} ({cid}) revs={len(rev_results)} "
                    f"kept={len(kept_tracks)}/{len(draft_tracks)} dt={time.time() - t_clip:.1f}s "
                    f"reqs={stats['requests']} errs={stats['errors']}",
                    flush=True,
                )

    review_path.write_text("\n".join(all_rev_lines) + ("\n" if all_rev_lines else ""))
    own_rev_tracks_path.write_text(json.dumps(own_post_review))
    own_search_path.write_text("\n".join(all_search_lines) + ("\n" if all_search_lines else ""))

    proc.terminate()
    try:
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
    vllm_log.close()

    res = {
        "model_tag": model_tag,
        "clips": len(clips),
        "vllm_startup_s": round(startup_s, 1),
        "wall_seconds": round(time.time() - t_start, 1),
        **stats,
    }
    summary_path.write_text(json.dumps(res, indent=2))
    volume.commit()
    print(f"[{model_tag}] DONE: {res}", flush=True)
    return res


@app.function(image=vllm_image, gpu="H200", volumes={str(ROOT): volume}, cpu=8, memory=65536, timeout=2400)
def eval_nemotron_19(clips: list[str], model_tag: str, ckpt_subpath: str, force: bool = False) -> dict:
    ckpt_path = str(ROOT / ckpt_subpath)
    cmd = [
        "vllm", "serve", ckpt_path,
        "--host", "127.0.0.1", "--port", "8000",
        "--trust-remote-code",
        "--mamba-ssm-cache-dtype", "float32",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.90",
        "--limit-mm-per-prompt", '{"image": 4}',
    ]
    return asyncio.run(_run_eval_19_via_vllm(clips, model_tag, cmd, ckpt_path, is_nemotron=True, concurrency=20, force=force))


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={str(ROOT): volume},
    secrets=[modal.Secret.from_dict({"HF_HOME": "/mnt/halo/hf"})],
    cpu=8,
    memory=65536,
    timeout=2400,
)
def eval_qwen_19(
    clips: list[str],
    model_tag: str,
    lora_subpath: str | None = None,
    force: bool = False,
    model_subpath: str | None = None,
) -> dict:
    base_model = str(ROOT / model_subpath) if model_subpath else "Qwen/Qwen3-VL-4B-Instruct"
    cmd = [
        "vllm", "serve", base_model,
        "--host", "127.0.0.1", "--port", "8000",
        "--trust-remote-code",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "hermes",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.90",
        "--limit-mm-per-prompt", '{"image": 4}',
    ]
    serve_name = base_model
    if lora_subpath and not model_subpath:
        lora_path = str(ROOT / lora_subpath)
        cmd += ["--enable-lora", "--lora-modules", f"zoom={lora_path}", "--max-lora-rank", "64"]
        serve_name = "zoom"
    return asyncio.run(_run_eval_19_via_vllm(clips, model_tag, cmd, serve_name, is_nemotron=False, concurrency=24, force=force))


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={str(ROOT): volume},
    secrets=[modal.Secret.from_dict({"HF_HOME": "/mnt/halo/hf"})],
    cpu=8,
    memory=65536,
    timeout=3600,
)
def eval_qwen36_35b(
    clips: list[str],
    model_tag: str,
    model_id_or_subpath: str = "Qwen/Qwen3.6-35B-A3B",
    force: bool = False,
) -> dict:
    model_ref = str(ROOT / model_id_or_subpath) if (ROOT / model_id_or_subpath).exists() else model_id_or_subpath
    cmd = [
        "vllm", "serve", model_ref,
        "--host", "127.0.0.1", "--port", "8000",
        "--trust-remote-code",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.90",
        "--limit-mm-per-prompt", '{"image": 4}',
    ]
    return asyncio.run(_run_eval_19_via_vllm(clips, model_tag, cmd, model_ref, is_nemotron=True, concurrency=20, force=force))


# ---------------------------------------------------------------------------
# Step 3: Score all 196 hand-labelled frames (80 val + 116 test)
# ---------------------------------------------------------------------------

def score_exhaustive(gt_by_key: dict, pred_by_key: dict, keys: list[tuple[str, int]], iou_thr: float = 0.50) -> dict:
    per_cls = {}
    tot_tp = tot_fp = tot_gt = 0
    empty_keys = [k for k in keys if len(gt_by_key.get(k, [])) == 0]
    empty_fp = sum(len(pred_by_key.get(k, [])) for k in empty_keys)
    for cls in CLASSES:
        gts = {}
        n_gt = 0
        for k in keys:
            boxes = [b for c, b in gt_by_key.get(k, []) if c == cls]
            gts[k] = {"boxes": boxes, "used": [False] * len(boxes)}
            n_gt += len(boxes)
        preds = []
        for k in keys:
            for c, sc, b in pred_by_key.get(k, []):
                if c == cls:
                    preds.append((sc, k, b))
        preds.sort(key=lambda x: x[0], reverse=True)
        tps, fps = [], []
        for sc, k, pb in preds:
            g = gts[k]
            best_i, best_iou = -1, 0.0
            for i, gb in enumerate(g["boxes"]):
                if g["used"][i]:
                    continue
                v = box_iou(pb, gb)
                if v > best_iou:
                    best_iou, best_i = v, i
            if best_iou >= iou_thr and best_i >= 0:
                g["used"][best_i] = True
                tps.append(1)
                fps.append(0)
            else:
                tps.append(0)
                fps.append(1)
        tp_sum, fp_sum = sum(tps), sum(fps)
        tot_tp += tp_sum
        tot_fp += fp_sum
        tot_gt += n_gt
        ap = 0.0
        if n_gt > 0 and preds:
            ct = cf = 0
            rec, prec = [], []
            for t, f in zip(tps, fps):
                ct += t
                cf += f
                rec.append(ct / n_gt)
                prec.append(ct / (ct + cf))
            mrec = [0.0] + rec + [1.0]
            mpre = [0.0] + prec + [0.0]
            for i in range(len(mpre) - 2, -1, -1):
                mpre[i] = max(mpre[i], mpre[i + 1])
            for i in range(1, len(mrec)):
                if mrec[i] != mrec[i - 1]:
                    ap += (mrec[i] - mrec[i - 1]) * mpre[i]
        per_cls[cls] = {
            "gt": n_gt,
            "tp": tp_sum,
            "fp": fp_sum,
            "prec": round(tp_sum / max(1, tp_sum + fp_sum) * 100, 2),
            "rec": round(tp_sum / max(1, n_gt) * 100, 2),
            "ap50": round(ap * 100, 2),
        }
    prec = tot_tp / max(1, tot_tp + tot_fp)
    rec = tot_tp / max(1, tot_gt)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    map_pv = (per_cls["person"]["ap50"] + per_cls["vehicle"]["ap50"]) / 2.0
    return {
        "frames": len(keys),
        "gt": tot_gt,
        "tp": tot_tp,
        "fp": tot_fp,
        "fn": tot_gt - tot_tp,
        "prec": round(prec * 100, 2),
        "rec": round(rec * 100, 2),
        "f1": round(f1 * 100, 2),
        "fp_per_frame": round(tot_fp / max(1, len(keys)), 2),
        "empty_frames": len(empty_keys),
        "empty_fp": empty_fp,
        "map50_pv": round(map_pv, 2),
        "per_cls": per_cls,
    }


def _tracks_to_frame_preds(
    tracks_by_clip: dict[str, list[dict]], nms_iou: float | None = None
) -> dict[tuple[str, int], list]:
    out = defaultdict(list)
    for cid, tracks in tracks_by_clip.items():
        for t in tracks:
            cls = t["class"]
            for b in t["boxes"]:
                out[(cid, int(b["frame"]))].append((cls, float(b.get("score", 1.0)), list(b["box"])))
    if nms_iou is None:
        return out
    deduped = defaultdict(list)
    for k, items in out.items():
        by_cls = defaultdict(list)
        for cls, sc, box in items:
            by_cls[cls].append((sc, box))
        for cls, citems in by_cls.items():
            citems.sort(key=lambda x: -x[0])
            kept: list[tuple[float, list[float]]] = []
            for sc, box in citems:
                if all(box_iou(box, kb) < nms_iou for _, kb in kept):
                    kept.append((sc, box))
            for sc, box in kept:
                deduped[k].append((cls, sc, box))
    return deduped


@app.function(image=cpu_image, volumes={str(ROOT): volume}, cpu=4, memory=16384, timeout=180)
def score_all_196() -> dict:
    coco = json.loads((HL_ROOT / "instances_default.json").read_text())
    cat_map = {c["id"]: c["name"] for c in coco["categories"]}
    img_info = {}
    for im in coco["images"]:
        m = re.match(r"^(.*)-kf(\d+)\.jpg$", im["file_name"])
        img_info[im["id"]] = (m.group(1), int(m.group(2)), im["width"], im["height"])

    gt_by_key = defaultdict(list)
    for ann in coco["annotations"]:
        cid, kf, w, h = img_info[ann["image_id"]]
        x, y, bw, bh = ann["bbox"]
        gt_by_key[(cid, kf)].append((cat_map[ann["category_id"]], [_clamp01(x / w), _clamp01(y / h), _clamp01((x + bw) / w), _clamp01((y + bh) / h)]))

    all_keys = sorted((cid, kf) for cid, kf, _, _ in img_info.values())
    val_keys = [k for k in all_keys if k[0].split(".")[-1] in VAL_CAMERAS]
    test_keys = [k for k in all_keys if k[0].split(".")[-1] in TEST_CAMERAS]
    all_cids = sorted({cid for cid, _ in all_keys})

    val_dir = ROOT / "meva-validation-inputs"
    avail_val_cids = {p.name for p in val_dir.iterdir() if p.is_dir()}

    # Load drafts for all 30 clips
    drafts = {}
    for c in all_cids:
        if c in avail_val_cids:
            drafts[c] = json.loads((val_dir / c / "draft.json").read_text())
        else:
            drafts[c] = json.loads((HL_ROOT / "inputs" / c / "draft.json").read_text())

    def load_sharded_jsonl(base_dir: Path, fname: str, cset: set[str]) -> dict[str, list[dict]]:
        by_c = defaultdict(list)
        for sh in range(4):
            p = base_dir / f"shard-0{sh}" / fname
            if p.exists():
                for line in p.read_text().splitlines():
                    r = json.loads(line)
                    if r["clip"] in cset:
                        by_c[r["clip"]].append(r)
        return by_c

    def load_19(model_tag: str) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
        d = HL_ROOT / "preds_19_v2" / model_tag
        revs, searches = defaultdict(list), defaultdict(list)
        for line in (d / "review.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                revs[r["clip"]].append(r)
        for line in (d / "own-selected-search.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                searches[r["clip"]].append(r)
        return revs, searches

    val11 = set(all_cids) & avail_val_cids
    c19 = set(all_cids) - avail_val_cids

    # Base Qwen3-VL-4B
    qb_val_raw = json.loads((ROOT / "meva-paired-validation-vllm-1/base.json").read_text())
    qb_val_map = qb_val_raw.get("tracks", qb_val_raw)
    qb_19_rev, qb_19_search = load_19("qwen-base")
    qwen_base_full = {}
    for c in all_cids:
        if c in val11 and c in qb_val_map:
            qwen_base_full[c] = qb_val_map[c]
        else:
            rev_t = _apply_reviews(drafts[c], qb_19_rev[c], apply_fix=True)
            qwen_base_full[c] = _apply_adds(rev_t, qb_19_search[c], add_score=0.25)

    # Qwen Zoom LoRA
    qz_val_rev = {}
    for sh in range(4):
        z = json.loads((ROOT / "meva-zoom-v2-full" / f"shard-0{sh}" / "zoom.json").read_text())["tracks"]
        for c, tr in z.items():
            if c in val11:
                qz_val_rev[c] = [t for t in tr if not t["id"].startswith("A")]
    qz_val_search = load_sharded_jsonl(ROOT / "meva-zoom-v2-full", "zoom-search.jsonl", val11)
    qz_19_rev, qz_19_search = load_19("qwen-zoom-lora")
    qwen_zoom_rev = {}
    qwen_zoom_full = {}
    for c in all_cids:
        if c in val11:
            qwen_zoom_rev[c] = qz_val_rev[c]
            qwen_zoom_full[c] = _apply_adds(qz_val_rev[c], qz_val_search[c], add_score=0.25)
        else:
            qwen_zoom_rev[c] = _apply_reviews(drafts[c], qz_19_rev[c], apply_fix=True)
            qwen_zoom_full[c] = _apply_adds(qwen_zoom_rev[c], qz_19_search[c], add_score=0.25)

    # Nemotron Stage 1
    n1_val_rev = load_sharded_jsonl(ROOT / "nemotron-stage1-meva-eval-v1", "review.jsonl", val11)
    n1_val_search = load_sharded_jsonl(ROOT / "nemotron-stage1-meva-eval-v1", "own-selected-search.jsonl", val11)
    n1_19_rev, n1_19_search = load_19("nemotron-stage1")
    nem1_rev, nem1_full = {}, {}
    for c in all_cids:
        revs = n1_val_rev[c] if c in val11 else n1_19_rev[c]
        srch = n1_val_search[c] if c in val11 else n1_19_search[c]
        nem1_rev[c] = _apply_reviews(drafts[c], revs, apply_fix=True)
        nem1_full[c] = _apply_adds(nem1_rev[c], srch, add_score=0.25)

    # Nemotron Stage 2
    n2_val_rev = load_sharded_jsonl(ROOT / "nemotron-stage2-meva-eval-v1", "review.jsonl", val11)
    n2_val_search = load_sharded_jsonl(ROOT / "nemotron-stage2-meva-eval-v1", "own-selected-search.jsonl", val11)
    n2_19_rev, n2_19_search = load_19("nemotron-stage2")
    nem2_rem, nem2_rev, nem2_full = {}, {}, {}
    for c in all_cids:
        revs = n2_val_rev[c] if c in val11 else n2_19_rev[c]
        srch = n2_val_search[c] if c in val11 else n2_19_search[c]
        nem2_rem[c] = _apply_reviews(drafts[c], revs, apply_fix=False)
        nem2_rev[c] = _apply_reviews(drafts[c], revs, apply_fix=True)
        nem2_full[c] = _apply_adds(nem2_rev[c], srch, add_score=0.25)

    # Nemotron Stage 2b and Stage 3 SMPO (optional, scored across all 30 clips if present)
    extra_arms: list[tuple[str, dict]] = []
    for tag, label in [
        ("nemotron-stage2b", "Nemotron Stage 2b"),
        ("nemotron-stage3-smpo", "Nemotron Stage 3 SMPO"),
        ("nemotron-stage3-hl", "Nemotron Stage 3b HL"),
        ("nemotron-stage3-hl-bal", "Nemotron Stage 3c HL-bal"),
        ("qwen-stage3-hl", "Qwen Stage 3b HL"),
        ("nemotron-stage4-grpo", "Nemotron Stage 4 GRPO"),
        ("qwen-stage4-grpo", "Qwen3-VL-4B Stage 4 GRPO"),
        ("qwen36-35b-base", "Qwen3.6-35B-A3B Base"),
        ("qwen36-35b-s3b", "Qwen3.6-35B-A3B Stage 3b HL"),
        ("qwen36-35b-grpo", "Qwen3.6-35B-A3B Stage 4 GRPO"),
    ]:
        tdir = HL_ROOT / "preds_19_v2" / tag
        if (tdir / "review.jsonl").exists():
            t_rev, t_search = load_19(tag)
            t_rem, t_rev_t, t_full = {}, {}, {}
            for c in all_cids:
                revs = t_rev[c]
                srch = t_search[c]
                t_rem[c] = _apply_reviews(drafts[c], revs, apply_fix=False)
                t_rev_t[c] = _apply_reviews(drafts[c], revs, apply_fix=True)
                t_full[c] = _apply_adds(t_rev_t[c], srch, add_score=0.25)
            extra_arms.extend([
                (f"{label} (own review, remove-only)", t_rem),
                (f"{label} (own review only)", t_rev_t),
                (f"{label} (own rev + zoom, add=0.25)", t_full),
            ])

    arms = [
        ("RT-DETR 0.30 + ByteTrack", drafts),
        ("Base Qwen3-VL-4B (review + search)", qwen_base_full),
        ("Qwen Zoom LoRA (own review only)", qwen_zoom_rev),
        ("Qwen Zoom LoRA (own rev + zoom, add=0.25)", qwen_zoom_full),
        ("Nemotron Stage 1 (own review only)", nem1_rev),
        ("Nemotron Stage 1 (own rev + zoom, add=0.25)", nem1_full),
        ("Nemotron Stage 2 (own review, remove-only)", nem2_rem),
        ("Nemotron Stage 2 (own review only)", nem2_rev),
        ("Nemotron Stage 2 (own rev + zoom, add=0.25)", nem2_full),
    ] + extra_arms

    report = {}
    for split_name, split_keys, nms_iou in [
        ("test_116", test_keys, None),
        ("test_116_nms70", test_keys, 0.70),
        ("val_80", val_keys, None),
        ("all_196", all_keys, None),
    ]:
        print(f"\n=== {split_name.upper()} ({len(split_keys)} frames, GT={sum(len(gt_by_key[k]) for k in split_keys)}, nms={nms_iou}) ===")
        print(f"{'Configuration':44s} | {'Prec':>6s} | {'Rec':>6s} | {'F1':>6s} | {'mAP50(PV)':>9s} | {'P_AP50':>6s} | {'V_AP50':>6s} | {'TP':>4s} | {'FP':>4s} | {'FP/fr':>5s} | {'EmpFP':>5s}")
        print("-" * 130)
        report[split_name] = {}
        for name, trk in arms:
            r = score_exhaustive(gt_by_key, _tracks_to_frame_preds(trk, nms_iou=nms_iou), split_keys)
            report[split_name][name] = r
            pc = r["per_cls"]
            print(
                f"{name:44s} | {r['prec']:5.1f}% | {r['rec']:5.1f}% | {r['f1']:5.1f}% | "
                f"{r['map50_pv']:8.1f}% | {pc['person']['ap50']:5.1f}% | {pc['vehicle']['ap50']:5.1f}% | "
                f"{r['tp']:4d} | {r['fp']:4d} | {r['fp_per_frame']:5.2f} | {r['empty_fp']:5d}"
            )

    (HL_ROOT / "benchmark_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main(
    force: bool = False,
    stage2b_only: bool = False,
    stage2b_ckpt: str = "nemotron-stage2b-v1-ckpt/checkpoint-501",
    stage3_only: bool = False,
    stage3_ckpt: str = "nemotron-stage3-smpo-v1-ckpt/checkpoint-263",
    stage3_hl_only: bool = False,
    stage3_hl_ckpt: str = "nemotron-stage3-hl-v1-ckpt/checkpoint-196",
    eval_stage3c_and_qwen: bool = False,
    stage3_hl_bal_ckpt: str = "nemotron-stage3-hl-bal-v1-ckpt/checkpoint-165",
    qwen_stage3_hl_model: str = "qwen-stage3-hl-v1-merged",
    stage4_grpo_only: bool = False,
    stage4_grpo_ckpt: str = "nemotron-stage4-grpo-v1-ckpt/checkpoint-87",
    qwen_stage4_grpo_only: bool = False,
    qwen_stage4_grpo_model: str = "qwen-stage4-grpo-v1-merged",
    qwen36_tag: str = "",
    qwen36_model: str = "Qwen/Qwen3.6-35B-A3B",
):
    repo = Path("/home/ubuntu/repos/halo-private")
    coco = json.loads(Path("/tmp/hand_labelled/annotations/instances_default.json").read_text())
    all_clips = sorted({re.match(r"^(.*)-kf(\d+)\.jpg$", im["file_name"]).group(1) for im in coco["images"]})

    if qwen_stage4_grpo_only:
        print(f"Evaluating qwen-stage4-grpo ({qwen_stage4_grpo_model}) on all {len(all_clips)} clips...")
        res = eval_qwen_19.remote(all_clips, "qwen-stage4-grpo", None, force=force, model_subpath=qwen_stage4_grpo_model)
        print("Qwen Stage 4 GRPO eval finished:", json.dumps(res, indent=2))
        report = score_all_196.remote()
        Path("/tmp/hand_labelled_benchmark_report.json").write_text(json.dumps(report, indent=2))
        print("Saved local report to /tmp/hand_labelled_benchmark_report.json")
        return

    if qwen36_tag:
        print(f"Evaluating {qwen36_tag} ({qwen36_model}) on all {len(all_clips)} clips...")
        res = eval_qwen36_35b.remote(all_clips, qwen36_tag, qwen36_model, force=force)
        print(f"{qwen36_tag} eval finished:", json.dumps(res, indent=2))
        report = score_all_196.remote()
        Path("/tmp/hand_labelled_benchmark_report.json").write_text(json.dumps(report, indent=2))
        print("Saved local report to /tmp/hand_labelled_benchmark_report.json")
        return

    if eval_stage3c_and_qwen:
        print(f"Evaluating nemotron-stage3-hl-bal ({stage3_hl_bal_ckpt}) + qwen-stage3-hl ({qwen_stage3_hl_model}) in parallel on {len(all_clips)} clips...")
        h_nem = eval_nemotron_19.spawn(all_clips, "nemotron-stage3-hl-bal", stage3_hl_bal_ckpt, force=force)
        h_qwen = eval_qwen_19.spawn(all_clips, "qwen-stage3-hl", None, force=force, model_subpath=qwen_stage3_hl_model)
        res_nem, res_qwen = h_nem.get(), h_qwen.get()
        print("Nemotron Stage 3c finished:", json.dumps(res_nem, indent=2))
        print("Qwen Stage 3b finished:", json.dumps(res_qwen, indent=2))
        report = score_all_196.remote()
        Path("/tmp/hand_labelled_benchmark_report.json").write_text(json.dumps(report, indent=2))
        print("Saved local report to /tmp/hand_labelled_benchmark_report.json")
        return

    if stage2b_only or stage3_only or stage3_hl_only or stage4_grpo_only:
        if stage4_grpo_only:
            tag, ckpt = "nemotron-stage4-grpo", stage4_grpo_ckpt
        elif stage3_hl_only:
            tag, ckpt = "nemotron-stage3-hl", stage3_hl_ckpt
        elif stage3_only:
            tag, ckpt = "nemotron-stage3-smpo", stage3_ckpt
        else:
            tag, ckpt = "nemotron-stage2b", stage2b_ckpt
        print(f"Evaluating {tag} ({ckpt}) on all {len(all_clips)} hand-labelled clips...")
        res = eval_nemotron_19.remote(all_clips, tag, ckpt, force=force)
        print(f"{tag} eval finished:", json.dumps(res, indent=2))
        report = score_all_196.remote()
        Path("/tmp/hand_labelled_benchmark_report.json").write_text(json.dumps(report, indent=2))
        print("Saved local report to /tmp/hand_labelled_benchmark_report.json")
        return

    existing = {line.strip().split("/")[-1] for line in Path("/tmp/val_inputs_ls.txt").read_text().splitlines() if line.strip()}
    missing = [c for c in all_clips if c not in existing]
    print(f"Total hand-labelled clips: {len(all_clips)} | already in val: {len(all_clips) - len(missing)} | to prep & eval: {len(missing)}")

    # Bundle origin/work:alive_labeler/ as tar.gz for exact prepare_pilot + RT-DETR + ByteTrack parity
    work_tar = subprocess.check_output(
        ["git", "archive", "--format=tar.gz", "origin/work", "alive_labeler"],
        cwd=str(repo),
    )

    prep_res = prep_missing_clips.remote(work_tar, missing, force=force)
    print("Prep complete:", prep_res)

    # Launch all 4 models in parallel on the 19 clips
    h_nem2 = eval_nemotron_19.spawn(missing, "nemotron-stage2", "nemotron-stage2-v1-ckpt/checkpoint-658", force=force)
    h_nem1 = eval_nemotron_19.spawn(missing, "nemotron-stage1", "nemotron-stage1-v1-ckpt/checkpoint-344", force=force)
    h_qzoom = eval_qwen_19.spawn(missing, "qwen-zoom-lora", "meva-zoom-v2-lora/checkpoint-2251", force=force)
    h_qbase = eval_qwen_19.spawn(missing, "qwen-base", None, force=force)

    eval_results = [h.get() for h in (h_nem2, h_nem1, h_qzoom, h_qbase)]
    print("All 4 models finished on 19 clips:", json.dumps(eval_results, indent=2))

    report = score_all_196.remote()
    Path("/tmp/hand_labelled_benchmark_report.json").write_text(json.dumps(report, indent=2))
    print("Saved local report to /tmp/hand_labelled_benchmark_report.json")
