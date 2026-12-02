import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from time import monotonic
from urllib.request import Request, urlopen

from alive_labeler.eval import evaluate
from alive_labeler.media import image_block
from alive_labeler.metrics import iou


def grounding_prompt(classes, frame_count):
    schema = '[{"bbox_2d":[x1,y1,x2,y2],"label":"class"}]'
    if frame_count > 1:
        schema = '[{"frame":0,"detections":' + schema + "}]"
    frames = " Include every frame index once, using an empty detections list if needed." if frame_count > 1 else ""
    return (
        "Detect every visible instance of these classes: "
        + json.dumps(classes)
        + ". Use exact class IDs as labels. Ground each object with tight bbox_2d coordinates "
        "in [x1,y1,x2,y2] order, as integers on a 0–1000 grid relative to its own image. "
        "Return only a JSON list in this format: " + schema + "." + frames
    )


def decode_boxes(content, frames, classes):
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content.strip(), flags=re.DOTALL)
    rows = json.loads(fenced[1] if fenced else content)
    if not isinstance(rows, list):
        raise ValueError("expected a JSON list")
    groups = [{"frame": frames[0], "detections": rows}] if len(frames) == 1 else rows
    seen, tracks = set(), []
    invalid = 0
    for group in groups:
        if (
            not isinstance(group, dict)
            or type(frame := group.get("frame")) is not int
            or frame not in frames
            or frame in seen
            or not isinstance(boxes := group.get("detections"), list)
        ):
            invalid += 1
            continue
        seen.add(frame)
        for row in boxes:
            if (
                not isinstance(row, dict)
                or not isinstance(label := row.get("label"), str)
                or label not in classes
                or not isinstance(box := row.get("bbox_2d"), list)
                or len(box) != 4
                or not all(type(value) is int and 0 <= value <= 1000 for value in box)
                or not (box[0] < box[2] and box[1] < box[3])
            ):
                invalid += 1
                continue
            tracks.append(
                {
                    "id": f"{frame}:{len(tracks)}",
                    "class": label,
                    "boxes": [{"frame": frame, "box": [value / 1000 for value in box]}],
                    "motion": "moving",
                }
            )
    return tracks, invalid, sorted(set(frames) - seen)


def mean_best_iou(clips, predictions):
    total = count = 0
    for clip in clips:
        by_frame_class = defaultdict(list)
        for track in predictions[clip["id"]]["tracks"]:
            for item in track["boxes"]:
                by_frame_class[item["frame"], track["class"]].append(item["box"])
        for track in clip["tracks"]:
            for item in track["boxes"]:
                candidates = by_frame_class[item["frame"], track["class"]]
                total += max((iou(item["box"], box) for box in candidates), default=0)
                count += 1
    return total / count if count else None


def completion(url, key, model, content):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 8192,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = Request(
        f"{url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    text = []
    finish_reason = None
    result = {}
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            result.update({key: chunk[key] for key in ("id", "model", "created") if key in chunk})
            if chunk.get("usage"):
                result["usage"] = chunk["usage"]
            for choice in chunk["choices"]:
                if delta := choice["delta"].get("content"):
                    text.append(delta)
                if choice["finish_reason"]:
                    finish_reason = choice["finish_reason"]
    if finish_reason is None:
        raise ValueError("Completion stream ended before a finish reason")
    return {**result, "choices": [{"message": {"content": "".join(text)}, "finish_reason": finish_reason}]}


def predict_clip(images, classes, mode, complete):
    groups = [[index] for index in range(len(images))] if mode == "frame" else [list(range(len(images)))]
    prediction = {"tracks": [], "tool_calls": {}}
    responses = []
    for frames in groups:
        prompt = grounding_prompt(classes, len(frames))
        content = [{"type": "text", "text": prompt}]
        for frame in frames:
            if len(frames) > 1:
                content.append({"type": "text", "text": f"Frame {frame}:"})
            image = image_block(images[frame].read_bytes(), "image/jpeg")
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:{image['mimeType']};base64,{image['data']}"}}
            )
        response = complete(content, len(frames))
        choice = response["choices"][0]
        try:
            tracks, invalid, missing = decode_boxes(choice["message"]["content"] or "", frames, classes)
        except ValueError:
            tracks, invalid, missing = [], 0, frames
        prediction["tracks"].extend(tracks)
        responses.append(
            {
                "frames": frames,
                "prompt": prompt,
                "response": response,
                "invalid_rows": invalid,
                "missing_frames": missing,
            }
        )
    for field, usage in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
        values = [row["response"].get("usage", {}).get(usage) for row in responses]
        prediction[field] = None if None in values else sum(values)
    return prediction, responses


def main():
    parser = argparse.ArgumentParser(description="Score raw Qwen3-VL native 0–1000 grounding")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--url", required=True, help="OpenAI-compatible base URL ending in /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", required=True, choices=("frame", "clip"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--old", type=Path, help="Directory with prior normalized 0–1 predictions")
    args = parser.parse_args()
    key = os.environ["ALIVE_LABELER_API_KEY"]
    data = json.loads(args.data.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    predictions = {}
    started = monotonic()

    def complete(content, _frame_count):
        return completion(args.url, key, args.model, content)

    for clip in data["clips"]:
        clip_id = clip["id"]
        images = [args.data.parent / frame["file"] for frame in clip["frames"]]
        prediction, responses = predict_clip(images, data["classes"], args.mode, complete)
        predictions[clip_id] = prediction
        (args.output / f"{clip_id}.json").write_text(json.dumps({"prediction": prediction, "responses": responses}))
        print(  # noqa: T201
            f"{clip_id}: {len(prediction['tracks'])} boxes, "
            f"{sum(len(row['missing_frames']) for row in responses)} missing frames, "
            f"{sum(row['invalid_rows'] for row in responses)} invalid rows",
            flush=True,
        )

    result = evaluate(args.data, None, 0.5, 0, reviewed=lambda clip, _: predictions[clip], stationary_ignore=True)
    result.update(
        model=args.model,
        mode=args.mode,
        mean_best_iou=mean_best_iou(data["clips"], predictions),
        wall_seconds=monotonic() - started,
    )
    if args.old:
        old = {clip: json.loads((args.old / f"{clip}.json").read_text())["prediction"] for clip in predictions}
        result["old_mean_best_iou"] = mean_best_iou(data["clips"], old)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
