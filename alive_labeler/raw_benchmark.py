import argparse
import io
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

from PIL import Image

from alive_labeler.budget import check_router_budget, openrouter_cost
from alive_labeler.correction import recall_by_height
from alive_labeler.falcon import byte_track
from alive_labeler.media import image_block, keyframe_image
from alive_labeler.metrics import iou, score, track_motion
from alive_labeler.pilot import GEMINI, OPENROUTER, QWEN, STRICT, TEACHER, write_json
from alive_labeler.raw_qwen import completion, decode_boxes, grounding_prompt
from alive_labeler.review import QWEN_KEYFRAME_MAX_PIXELS

MODELS = {
    "gemini": GEMINI,
    "glm": "z-ai/glm-5.4",
    "opus": "anthropic/claude-opus-5.5",
    "qwen": TEACHER,
    "qwen4b": QWEN,
}
GLM_PROVIDER = {"only": ["baseten"], "allow_fallbacks": False, "max_price": {"prompt": 1.4, "completion": 4.4}}
GLM_REASONING = {"effort": "low"}
QWEN4B_HOURLY_RATE = 1.0


def tiles(width, height):
    w, h = (115 * width + 199) // 200, (115 * height + 199) // 200
    return [(x, y, x + w, y + h) for y in dict.fromkeys((0, height - h)) for x in dict.fromkeys((0, width - w))]


def stitch(groups, width, height, *, use_confidence=False):
    ranked = []
    for tile_index, (region, tracks) in enumerate(groups):
        left, top, right, bottom = region
        for track in tracks:
            row = track["boxes"][0]
            x, y, r, b = row["box"]
            clearance = min(
                [
                    1,
                    *([x] if left else []),
                    *([y] if top else []),
                    *([1 - r] if right < width else []),
                    *([1 - b] if bottom < height else []),
                ]
            )
            box = [
                (left + x * (right - left)) / width,
                (top + y * (bottom - top)) / height,
                (left + r * (right - left)) / width,
                (top + b * (bottom - top)) / height,
            ]
            priority = (row["score"], clearance) if use_confidence else (clearance,)
            ranked.append((priority, tile_index, {**track, "boxes": [{**row, "box": box}]}))
    kept = []
    for _, tile, track in sorted(ranked, key=lambda item: item[0], reverse=True):
        box = track["boxes"][0]["box"]
        if any(
            previous != tile and other["class"] == track["class"] and iou(other["boxes"][0]["box"], box) >= 0.5
            for previous, other in kept
        ):
            continue
        kept.append((tile, track))
    return [track for _, track in kept]


def tracked(raw, frame_count, *, preserve_unmatched=False):
    groups = defaultdict(lambda: [[] for _ in range(frame_count)])
    for track in raw:
        row = track["boxes"][0]
        groups[track["class"]][row["frame"]].append(row)
    return [
        {"id": f"{label}:{oid}", "class": label, "boxes": boxes, "motion": track_motion(boxes)}
        for label, frames in groups.items()
        for oid, boxes in byte_track(frames, preserve_unmatched=preserve_unmatched).items()
    ]


def collect(path, frame, classes, model, mode, complete):
    prompt = grounding_prompt(classes, 1, box_format=model)
    with Image.open(path) as source:
        width, height = source.size
        regions = tiles(width, height) if mode == "tile" else [(0, 0, width, height)]
        groups, records = [], []
        for region in regions:
            if mode == "tile":
                buffer = io.BytesIO()
                source.crop(region).convert("RGB").save(buffer, "JPEG", quality=95)
                block = image_block(buffer.getvalue(), "image/jpeg")
            else:
                block = keyframe_image(path, QWEN_KEYFRAME_MAX_PIXELS if model == "qwen4b" else None)
            started = monotonic()
            result = complete(
                [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{block['mimeType']};base64,{block['data']}"}},
                ]
            )
            elapsed = monotonic() - started
            choice = result["choices"][0]
            try:
                boxes, invalid, missing = decode_boxes(
                    choice["message"]["content"], [frame], classes, box_format=model
                )
            except ValueError:
                boxes, invalid, missing = [], 0, [frame]
            records.append(
                {
                    "frame": frame,
                    "region": region,
                    "prompt": prompt,
                    "seconds": elapsed,
                    "response": result,
                    "invalid_rows": invalid,
                    "invalid_response": bool(invalid or missing),
                    "truncated": choice["finish_reason"] == "length",
                    "boxes": len(boxes),
                }
            )
            groups.append((region, boxes))
    return stitch(groups, width, height) if mode == "tile" else groups[0][1], records


def run(manifest, output, model, mode, budget, replay=None, *, resume=False):
    data = json.loads(manifest.read_text())
    clips, classes = data["clips"], data["classes"]
    output.mkdir(parents=True, exist_ok=resume)
    local = model == "qwen4b"
    comparison_only = model in ("gemini", "glm", "opus")
    provider = {"glm": GLM_PROVIDER, "qwen": STRICT}.get(model)
    url = os.environ["QWEN_URL"] if local else OPENROUTER
    key = None if replay else os.environ["ALIVE_LABELER_API_KEY" if local else "INTEL_OPENROUTER_API_KEY"]
    metadata = {
        "model": MODELS[model],
        "comparison_only": comparison_only,
        "training_eligible": False,
        "purpose": "comparison_only" if comparison_only else "evaluation_only",
        "provider": provider,
        "mode": mode,
        "max_tokens": 8192,
        "replay": bool(replay),
    }
    if model == "glm":
        metadata["reasoning"] = GLM_REASONING
    metadata_path = output / "trace-metadata.json"
    if resume and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError("Existing benchmark metadata does not match")
    if not resume:
        write_json(metadata_path, metadata)
    truth = {clip["id"]: clip["tracks"] for clip in clips}
    raw, linked, reports = {}, {}, {}
    usage_costs = []
    expected = sum(len(c["frames"]) for c in clips)
    check_router_budget([], expected, budget)
    active_seconds = 0

    def endpoint_cost(seconds):
        return seconds * QWEN4B_HOURLY_RATE / 3600

    def complete(content):
        options = {
            "comparison_only": model == "gemini",
            "provider": provider,
            "max_tokens": 8192,
        }
        if model == "glm":
            options["reasoning"] = GLM_REASONING
        try:
            return completion(url, key, MODELS[model], content, **options)
        except ValueError as error:
            if str(error) != "Completion stream ended before a finish reason":
                raise
        return completion(
            url,
            key,
            MODELS[model],
            content,
            **options,
        )

    def capture(job):
        path, frame = job
        try:
            return collect(path, frame, classes, model, mode, complete), None
        except (OSError, ValueError) as error:
            return None, str(error)

    for clip in clips:
        cid = clip["id"]
        saved = output / f"{cid}.json"
        start = monotonic()
        if replay:
            archived = json.loads((replay / f"{cid}.json").read_text())
            rows = archived["prediction"]["tracks"]
            records = archived["responses"]
            assert all(r["prompt"] == grounding_prompt(classes, 1, box_format=model) for r in records)
            assert [r["frames"] for r in records] == [[i] for i in range(len(clip["frames"]))]
            for row in records:
                row.update(
                    truncated=row["response"]["choices"][0]["finish_reason"] == "length",
                    invalid_response=bool(row["invalid_rows"] or row["missing_frames"]),
                )
            seconds = archived["prediction"].get("elapsed_s")
        elif resume and saved.exists():
            prior = json.loads(saved.read_text())
            rows, records = prior["raw"], prior["responses"]
            seconds = prior.get("wall_seconds")
            if not local:
                for frame in range(len(clip["frames"])):
                    costs = [
                        openrouter_cost(row["response"].get("usage", {})) for row in records if row["frame"] == frame
                    ]
                    usage_costs.append(None if None in costs else sum(costs))
                check_router_budget(usage_costs, expected, budget)
        else:
            rows, records = [], []
            jobs = [(manifest.parent / f["file"], i) for i, f in enumerate(clip["frames"])]
            # Admit a small batch, then enforce the cost projection before admitting another.
            with ThreadPoolExecutor(max_workers=4) as executor:
                for index in range(0, len(jobs), 4):
                    errors = []
                    for result, error in executor.map(capture, jobs[index : index + 4]):
                        if error is not None:
                            errors.append(error)
                            continue
                        boxes, batch = result
                        rows.extend(boxes)
                        records.extend(batch)
                        if not local:
                            costs = [openrouter_cost(r["response"].get("usage", {})) for r in batch]
                            usage_costs.append(None if None in costs else sum(costs))
                    write_json(output / f"{cid}.partial.json", records)
                    if errors:
                        raise RuntimeError(f"{model} {mode} {cid}: {errors[0]}")
                    if local:
                        if endpoint_cost(active_seconds + monotonic() - start) >= budget:
                            raise RuntimeError("Stopping: estimated Qwen 4B endpoint cost reached the arm budget")
                    else:
                        check_router_budget(usage_costs, expected, budget)
            seconds = monotonic() - start
        if local:
            active_seconds += seconds
        raw[cid] = [{**row, "id": str(i)} for i, row in enumerate(rows)]
        linked[cid] = tracked(raw[cid], len(clip["frames"]))
        counts = Counter(key for rec in records for key in ("truncated", "invalid_response") if rec[key])
        costs = [openrouter_cost(r["response"].get("usage", {})) for r in records]
        reports[cid] = {
            "cost": endpoint_cost(seconds) if local else None if None in costs else sum(costs),
            "wall_seconds": seconds,
            "requests": len(records),
            "request_seconds": None if replay else sum(row["seconds"] for row in records),
            "raw_boxes": len(rows),
            "tracked_boxes": sum(len(track["boxes"]) for track in linked[cid]),
            "invalid_rows": sum(rec["invalid_rows"] for rec in records),
            **{k: counts[k] for k in ("truncated", "invalid_response")},
        }
        write_json(saved, {"raw": raw[cid], "tracked": linked[cid], "responses": records, "wall_seconds": seconds})
        partial = output / f"{cid}.partial.json"
        partial.unlink(missing_ok=True)
        print(model, mode, cid[-4:], reports[cid], flush=True)  # noqa: T201
    write_json(
        output / "metrics.json",
        {
            stage: {
                "recall": recall_by_height(clips, boxes, classes),
                "map50": score(truth, boxes, classes, 0.5)["map_at_0_5"],
                "stationary_ignore_map50": score(truth, boxes, classes, 0.5, ignore_stationary=True)["map_at_0_5"],
            }
            for stage, boxes in (("raw", raw), ("tracked", linked))
        }
        | {"per_clip": reports},
    )


def main():
    parser = argparse.ArgumentParser(description="Benchmark raw full-frame or tiled MEVA grounding")
    for name in ("data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--mode", choices=("frame", "tile"), required=True)
    parser.add_argument("--budget", type=float)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--resume", action="store_true", help="Reuse complete clips from the same live arm")
    args = parser.parse_args()
    if args.replay and (args.model, args.mode) != ("gemini", "frame"):
        parser.error("replay requires the archived Gemini full-frame arm")
    if not args.replay and args.budget is None:
        parser.error("live runs need --budget")
    if args.replay and args.resume:
        parser.error("--resume is only for live arms")
    run(args.data, args.output, args.model, args.mode, args.budget, args.replay, resume=args.resume)


if __name__ == "__main__":
    main()
