import argparse
import json
import os
from collections import Counter
from pathlib import Path

from alive_labeler.draft import validate_tracks
from alive_labeler.export import selected_trace
from alive_labeler.falcon import falcon_detector, mock_detect, run_falcon
from alive_labeler.metrics import score, score_events
from alive_labeler.taxonomy import MEVA_FROM_COCO


def evaluate(manifest, predict, recall_target, seed, *, reviewed=None, stationary_ignore=False):
    data = json.loads(manifest.read_text())
    if data["schema_version"] != 1 or not data["clips"] or not data["classes"]:
        raise ValueError("expected a nonempty version 1 clip manifest")
    classes = data["classes"]
    truth, predictions, per_clip = {}, {}, {}
    event_truth, event_predictions = {}, {}
    for clip in data["clips"]:
        clip_id = clip["id"]
        if clip_id in truth or not clip["frames"]:
            raise ValueError("expected unique clip IDs and nonempty frame lists")
        frames = [manifest.parent / frame["file"] for frame in clip["frames"]]
        validate_tracks(clip["tracks"], len(frames), classes)
        truth[clip_id] = clip["tracks"]
        prediction = reviewed(clip_id, classes) if reviewed else predict(frames, classes, seed)
        validate_tracks(prediction["tracks"], len(frames), classes)
        predictions[clip_id] = prediction["tracks"]
        if "events" in prediction and "events" in clip:
            event_truth[clip_id] = clip["events"]
            event_predictions[clip_id] = prediction["events"]
        per_clip[clip_id] = {
            "tool_calls": prediction["tool_calls"],
            "input_tokens": prediction["input_tokens"],
            "output_tokens": prediction["output_tokens"],
        }
    calls = Counter()
    for usage in per_clip.values():
        calls.update(usage["tool_calls"])
    input_tokens, output_tokens = (
        None
        if any(usage[field] is None for usage in per_clip.values())
        else sum(usage[field] for usage in per_clip.values())
        for field in ("input_tokens", "output_tokens")
    )
    return {
        **score(truth, predictions, classes, recall_target),
        **(
            {
                "map_at_0_5_stationary_ignore": score(
                    truth, predictions, classes, recall_target, ignore_stationary=True
                )["map_at_0_5"]
            }
            if stationary_ignore
            else {}
        ),
        **({"events": score_events(event_truth, event_predictions)} if event_truth else {}),
        "seed": seed,
        "clips": len(per_clip),
        "tool_calls": dict(calls),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "tokens": None if input_tokens is None or output_tokens is None else input_tokens + output_tokens,
        "per_clip": per_clip,
    }


def reviewed_prediction(directory, classes):
    labels = json.loads((directory / "labels.json").read_text())
    entries = selected_trace(directory / "session.jsonl")
    messages = [entry["message"] for entry in entries[1:] if entry["type"] == "message"]
    submitted = [msg for msg in messages if msg.get("toolName") == "submit" and not msg["isError"]]
    if not submitted or json.loads(submitted[-1]["content"][0]["text"]) != labels:
        raise ValueError("reviewed labels do not match a successful Pi submission")
    user = next(msg for msg in messages if msg["role"] == "user")
    mode = json.loads(next(part["text"] for part in user["content"] if part["type"] == "text"))["class_mode"]
    if mode == "coco":
        projected = []
        for track in labels["tracks"]:
            if (label := MEVA_FROM_COCO.get(track["class"])) in classes:
                projected.append({**track, "class": label})
        labels["tracks"] = projected
    calls = Counter(msg["toolName"] for msg in messages if msg["role"] == "toolResult")
    usage = [msg["usage"] for msg in messages if msg["role"] == "assistant"]
    return {
        **labels,
        "tool_calls": dict(calls),
        "input_tokens": sum(item["input"] + item["cacheRead"] + item["cacheWrite"] for item in usage),
        "output_tokens": sum(item["output"] for item in usage),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score clip labels at IoU 0.5")
    parser.add_argument("--model", choices=("mock", "falcon", "pi"), required=True)
    parser.add_argument("--data", type=Path, required=True, help="Path to a clip manifest")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--matched-recall", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--stationary-ignore", action="store_true", help="Also report AP ignoring unmatched stationary predictions"
    )
    parser.add_argument("--falcon-url", help="Existing Falcon Perception /v1/predictions URL")
    parser.add_argument("--reviews", type=Path, help="Directory holding one Pi review subdirectory per clip ID")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or not 0 < args.matched_recall <= 1:
        parser.error("threshold must be in [0, 1] and matched recall in (0, 1]")
    if (args.model == "falcon") != bool(args.falcon_url) or (args.model == "pi") != bool(args.reviews):
        parser.error("provide --falcon-url only for falcon and --reviews only for pi")
    detect = (
        falcon_detector(args.falcon_url, api_key=os.environ.get("ALIVE_LABELER_FALCON_API_KEY"))
        if args.falcon_url
        else mock_detect
    )

    def predict(frames, classes, _seed):
        return run_falcon(frames, classes, detect, threshold=args.threshold)

    def reviewed(clip_id, classes):
        return reviewed_prediction(args.reviews / clip_id, classes)

    result = evaluate(
        args.data,
        predict,
        args.matched_recall,
        args.seed,
        reviewed=reviewed if args.reviews else None,
        stationary_ignore=args.stationary_ignore,
    )
    result.update(model=args.model, threshold=args.threshold)
    print(json.dumps(result, indent=2, allow_nan=False))  # noqa: T201


if __name__ == "__main__":
    main()
