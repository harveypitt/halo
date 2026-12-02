import argparse
import json
from collections import Counter
from pathlib import Path

from alive_labeler.falcon import falcon_detector, mock_detect, run_falcon
from alive_labeler.harness import validate_labels
from alive_labeler.metrics import score


def evaluate(manifest, predict, recall_target, seed):
    data = json.loads(manifest.read_text())
    if data["schema_version"] != 1 or not data["clips"] or not data["classes"]:
        raise ValueError("expected a nonempty version 1 clip manifest")
    classes = data["classes"]
    truth, predictions, per_clip = {}, {}, {}
    for clip in data["clips"]:
        clip_id = clip["id"]
        if clip_id in truth or not clip["frames"]:
            raise ValueError("expected unique clip IDs and nonempty frame lists")
        frames = [manifest.parent / frame["file"] for frame in clip["frames"]]
        validate_labels({"tracks": clip["tracks"], "description": "Ground truth."}, len(frames), classes)
        truth[clip_id] = clip["tracks"]
        prediction = predict(frames, classes, seed)
        labels = {key: prediction[key] for key in ("tracks", "description")}
        validate_labels(labels, len(frames), classes)
        predictions[clip_id] = labels["tracks"]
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
        "seed": seed,
        "clips": len(per_clip),
        "tool_calls": dict(calls),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "tokens": None if input_tokens is None or output_tokens is None else input_tokens + output_tokens,
        "per_clip": per_clip,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score clip labels at IoU 0.5")
    parser.add_argument("--model", choices=("mock", "falcon"), required=True)
    parser.add_argument("--data", type=Path, required=True, help="Path to a clip manifest")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--matched-recall", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--falcon-url", help="Existing Falcon Perception /v1/predictions URL")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or not 0 < args.matched_recall <= 1:
        parser.error("threshold must be in [0, 1] and matched recall in (0, 1]")
    if (args.model == "falcon") != bool(args.falcon_url):
        parser.error("--falcon-url is required for falcon and not allowed for mock")
    detect = mock_detect if args.model == "mock" else falcon_detector(args.falcon_url)

    def predict(frames, classes, _seed):
        return run_falcon(frames, classes, detect, threshold=args.threshold)

    result = evaluate(args.data, predict, args.matched_recall, args.seed)
    result.update(model=args.model, threshold=args.threshold)
    print(json.dumps(result, indent=2, allow_nan=False))  # noqa: T201


if __name__ == "__main__":
    main()
