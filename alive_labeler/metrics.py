from collections import defaultdict
from itertools import accumulate, combinations, groupby, pairwise
from math import hypot

from scipy.optimize import linear_sum_assignment

IOU_THRESHOLD = 0.5
STATIONARY_DISPLACEMENT = 0.25


def track_motion(boxes):
    if len(boxes) < 2:
        return "moving"
    for a, b in combinations((item["box"] for item in boxes), 2):
        dx = (a[0] + a[2] - b[0] - b[2]) / (a[2] - a[0] + b[2] - b[0])
        dy = (a[1] + a[3] - b[1] - b[3]) / (a[3] - a[1] + b[3] - b[1])
        if hypot(dx, dy) > STATIONARY_DISPLACEMENT:
            return "moving"
    return "stationary"


def iou(a, b):
    ax, ay, ar, ab = a
    bx, by, br, bb = b
    overlap = max(0, min(ar, br) - max(ax, bx)) * max(0, min(ab, bb) - max(ay, by))
    return overlap / ((ar - ax) * (ab - ay) + (br - bx) * (bb - by) - overlap)


def _observations(tracks_by_clip):
    by_class = defaultdict(list)
    for clip, tracks in tracks_by_clip.items():
        for track in tracks:
            for item in track["boxes"]:
                by_class[track["class"]].append(((clip, item["frame"]), (clip, track["id"]), item))
    return by_class


def _match_observations(truth, predictions):
    by_frame = defaultdict(dict)
    for frame, track, item in truth:
        by_frame[frame][track] = item["box"]
    for frame, prediction_id, item in sorted(predictions, key=lambda row: -row[2].get("score", 1.0)):
        candidates = by_frame[frame]
        overlap, track = max(((iou(item["box"], box), track) for track, box in candidates.items()), default=(0, None))
        if overlap >= IOU_THRESHOLD:
            del candidates[track]
            yield frame, prediction_id, item, track
        else:
            yield frame, prediction_id, item, None


def _ranked_matches(truth, predictions, stationary):
    return [
        (item.get("score", 1.0), int(track is not None))
        for _, prediction_id, item, track in _match_observations(truth, predictions)
        if track is not None or prediction_id not in stationary
    ]


def _curve(ranked):
    seen = hits = 0
    for _, group in groupby(ranked, key=lambda row: row[0]):
        matches = [matched for _, matched in group]
        seen += len(matches)
        hits += sum(matches)
        yield hits, hits / seen


def _average_precision(ranked, positives):
    curve = [(0, 0.0), *_curve(ranked)]
    envelope = list(accumulate((precision for _, precision in reversed(curve)), max))[::-1]
    return sum(
        (hits - previous_hits) / positives * precision
        for ((previous_hits, _), (hits, _)), precision in zip(pairwise(curve), envelope[1:], strict=True)
    )


def _best_precision_at_recall(curve, positives, requested):
    if not positives:
        return None
    return max((precision for hits, precision in curve if hits / positives >= requested), default=None)


def _id_matches(truth, predictions):
    gt_frames, pred_frames = defaultdict(dict), defaultdict(dict)
    for frame, track, item in truth:
        gt_frames[track][frame] = item["box"]
    for frame, track, item in predictions:
        pred_frames[track][frame] = item["box"]
    score = 0
    for clip in {clip for clip, _ in gt_frames} & {clip for clip, _ in pred_frames}:
        actual = [frames for key, frames in gt_frames.items() if key[0] == clip]
        inferred = [frames for key, frames in pred_frames.items() if key[0] == clip]
        weights = [
            [
                sum(iou(gt[frame], pred[frame]) >= IOU_THRESHOLD for frame in gt.keys() & pred.keys())
                for pred in inferred
            ]
            for gt in actual
        ]
        rows, columns = linear_sum_assignment(weights, maximize=True)
        score += sum(weights[row][col] for row, col in zip(rows, columns, strict=True))
    return score


def score(truth, predictions, classes, recall_target, *, ignore_stationary=False):
    actual, inferred = _observations(truth), _observations(predictions)
    stationary = {
        (clip, track["id"])
        for clip, tracks in predictions.items()
        for track in tracks
        if ignore_stationary and track_motion(track["boxes"]) == "stationary"
    }
    ranked = {label: _ranked_matches(actual[label], inferred[label], stationary) for label in classes}
    per_class_ap = {
        label: _average_precision(ranked[label], len(actual[label])) if actual[label] else None for label in classes
    }
    aps = [ap for ap in per_class_ap.values() if ap is not None]
    pooled = sorted((row for rows in ranked.values() for row in rows), key=lambda row: -row[0])
    positives = sum(len(actual[label]) for label in classes)
    proposals = sum(len(inferred[label]) for label in classes)
    hits = sum(matched for _, matched in pooled)
    idtp = sum(_id_matches(actual[label], inferred[label]) for label in classes)
    return {
        "map_at_0_5": sum(aps) / len(aps) if aps else None,
        "ap_at_0_5_by_class": per_class_ap,
        "precision": hits / len(pooled) if pooled else None,
        "recall": hits / positives if positives else None,
        "matched_recall_target": recall_target,
        "precision_at_matched_recall": _best_precision_at_recall(_curve(pooled), positives, recall_target),
        "idf1": 2 * idtp / (positives + proposals) if positives or proposals else None,
    }


def score_events(truth, predictions):
    actual, inferred = set(), set()
    for clip, events in truth.items():
        evidence = {frame for event in events for frame in event["evidence_frames"]}
        actual.update((clip, event["type"], frame) for event in events for frame in event["evidence_frames"])
        inferred.update(
            (clip, event["type"], frame)
            for event in predictions.get(clip, ())
            for frame in event["evidence_frames"]
            if frame in evidence
        )
    hits = len(actual & inferred)
    return {
        "annotated_labels": len(actual),
        "predicted_labels": len(inferred),
        "precision": hits / len(inferred) if inferred else None,
        "recall": hits / len(actual) if actual else None,
        "f1": 2 * hits / (len(inferred) + len(actual)) if inferred or actual else None,
    }
