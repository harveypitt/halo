import argparse
import json
import os
from collections import Counter
from pathlib import Path

from alive_labeler.budget import check_router_budget
from alive_labeler.correction import assess_fix, recall_by_height
from alive_labeler.detector_tools import coco_detector
from alive_labeler.draft import Draft
from alive_labeler.export import selected_trace
from alive_labeler.falcon import falcon_detector
from alive_labeler.metrics import _match_observations, _observations, score
from alive_labeler.pilot import GEMINI, OPENROUTER, QWEN, STRICT, TEACHER, review_usage, write_json
from alive_labeler.review import OutputBudgetError, run_review
from alive_labeler.taxonomy import COCO_CATEGORIES, MEVA_FROM_COCO

MEVA_CLASSES = {name: MEVA_FROM_COCO[str(key)] for key, name in COCO_CATEGORIES.items() if str(key) in MEVA_FROM_COCO}


def proposal_tracks(observations, *, statuses=("accepted",)):
    return [
        {
            "id": item["id"],
            "class": item["class"],
            "boxes": [{"frame": item["frame"], "box": item["box"], "score": item.get("score", 0.25)}],
        }
        for item in observations.values()
        if item["status"] in statuses
    ]


def edit_statistics(before, after, truth):
    truth_rows = _observations({"clip": truth})
    prediction_rows = _observations({"clip": proposal_tracks(before)})
    matched = {
        identity[1]
        for label, rows in prediction_rows.items()
        for _, identity, _, track in _match_observations(truth_rows[label], rows)
        if track is not None
    }
    fixes, rejects = [], Counter()
    for key, old in before.items():
        current = after[key]
        if current["status"] == "rejected" and old["status"] == "accepted":
            rejects["wrong" if key in matched else "correct"] += 1
        if old["box"] != current["box"]:
            fixes.append({"id": key, **assess_fix(old, current, truth)})
    return fixes, rejects


def review_clip(directory, clip, frames, classes, detect, coco, *, url, model, arm):
    draft = Draft(
        frames,
        [item["time_s"] for item in clip["frames"]],
        classes,
        detect,
        detect_coco=coco,
        coco_classes=MEVA_CLASSES,
    )
    snapshots = {}
    fixes, rejects = [], Counter()

    def capture(name, previous, current):
        if name == "detect_coco":
            snapshots["plain_0.01"] = proposal_tracks(current["observations"], statuses=("accepted", "candidate"))
            snapshots["plain_0.25"] = proposal_tracks(current["observations"])
        if name == "track" and "pre_review" not in snapshots:
            snapshots["pre_review"] = proposal_tracks(current["observations"])
        if name == "detect_falcon" and "post_review" not in snapshots:
            snapshots["post_review"] = proposal_tracks(previous["observations"])
        if name == "edit":
            rows, counts = edit_statistics(previous["observations"], current["observations"], clip["tracks"])
            fixes.extend(rows)
            rejects.update(counts)

    error = None
    try:
        result = run_review(
            draft,
            directory,
            url=url,
            model=model,
            mode="custom",
            provider=STRICT if arm == "teacher" else None,
            clip_id=clip["id"],
            comparison_only=arm == "gemini",
            on_tool=capture,
        )
    except OutputBudgetError as exc:
        result, error = None, str(exc)
    observations = draft.state["observations"]
    snapshots["final"] = proposal_tracks(observations)
    snapshots.setdefault("post_review", snapshots["final"])
    trace = directory / "session.jsonl"
    messages = [entry["message"] for entry in selected_trace(trace) if entry["type"] == "message"]
    errors = [
        message["errorMessage"]
        for message in messages
        if message["role"] == "assistant" and message.get("errorMessage")
    ]
    return {
        **snapshots,
        **review_usage(messages, draft.detections),
        "submitted": result is not None,
        "errors": [*errors, *([error] if error else [])],
        "fixes": fixes,
        "rejects": dict(rejects),
        "output": result,
    }


def summarize(clips, classes, results):
    truth = {clip["id"]: clip["tracks"] for clip in clips}
    report = {}
    for phase in ("plain_0.01", "plain_0.25", "pre_review", "post_review", "final"):
        complete = [clip for clip in clips if phase in results[clip["id"]]]
        predictions = {clip["id"]: results[clip["id"]][phase] for clip in complete}
        known = {clip: truth[clip] for clip in predictions}
        report[phase] = {
            "clips": len(complete),
            "boxes": sum(map(len, predictions.values())),
            "recall_by_height": recall_by_height(complete, predictions, classes),
            **score(known, predictions, classes, 0.5),
        }
    fixes = [fix for result in results.values() for fix in result["fixes"]]
    eligible = [fix for fix in fixes if "before_iou" in fix]
    report["fixes"] = {
        **Counter(fix["outcome"] for fix in fixes),
        **{
            key: sum(fix[key] for fix in eligible) / len(eligible) if eligible else None
            for key in ("before_iou", "after_iou")
        },
    }
    rejects = Counter()
    for result in results.values():
        rejects.update(result["rejects"])
    report["rejects"] = dict(rejects)
    report["valid_submissions"] = sum(result["submitted"] for result in results.values())
    return report


def main():
    parser = argparse.ArgumentParser(description="Score a COCO-first two-detector MEVA review")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--falcon-url", required=True)
    parser.add_argument("--qwen-url")
    parser.add_argument(
        "--arms", nargs="+", choices=("teacher", "qwen", "gemini"), default=("teacher", "qwen", "gemini")
    )
    parser.add_argument("--router-budget", type=float, default=5.0)
    args = parser.parse_args()
    if "qwen" in args.arms and not args.qwen_url:
        parser.error("--qwen-url is required for the qwen arm")
    data = json.loads(args.data.read_text())
    args.output.mkdir()
    key = os.environ["HF_TOKEN_HALO"]
    coco = coco_detector()
    detect = falcon_detector(args.falcon_url, api_key=key, image_size=512, max_tokens=768)
    costs = []
    router_clips = len(data["clips"]) * sum(arm != "qwen" for arm in args.arms)
    for arm in args.arms:
        router = arm != "qwen"
        os.environ["ALIVE_LABELER_API_KEY"] = os.environ["INTEL_OPENROUTER_API_KEY"] if router else key
        url = OPENROUTER if router else args.qwen_url
        model = {"teacher": TEACHER, "qwen": QWEN, "gemini": GEMINI}[arm]
        root = args.output / arm
        root.mkdir()
        predictions = {}
        for clip in data["clips"]:
            directory = root / clip["id"]
            frames = [args.data.parent / item["file"] for item in clip["frames"]]
            result = review_clip(directory, clip, frames, data["classes"], detect, coco, url=url, model=model, arm=arm)
            predictions[clip["id"]] = result
            write_json(directory / "detector-review.json", result)
            print(  # noqa: T201
                arm, clip["id"], result["submitted"], result["tool_calls"], result["router_cost_usd"], flush=True
            )
            if router:
                costs.append(result["router_cost_usd"])
                check_router_budget(costs, router_clips, args.router_budget)
        write_json(root / "metrics.json", summarize(data["clips"], data["classes"], predictions))


if __name__ == "__main__":
    main()
