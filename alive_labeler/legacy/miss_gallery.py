import argparse
import base64
import io
import json
from collections import Counter, defaultdict, deque
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from alive_labeler.metrics import IOU_THRESHOLD, _match_observations, _observations, iou

REASONS = ("No overlap", "Loose or partial", "Class mismatch", "Duplicate or merged")
SIZES = ("<40 px", "40–<100 px", "≥100 px")
COLORS = ("#34f56c", "#ff48df", "#ffe275")


def coverage(box, other):
    x, y, r, b = box
    a, c, d, e = other
    return max(0, min(r, d) - max(x, a)) * max(0, min(b, e) - max(y, c)) / ((r - x) * (b - y))


def categorize(box, label, candidates, frame_truth):
    x, y, r, b = box
    ranked = sorted(
        ((iou(box, item["box"]), item) for item in candidates),
        key=lambda pair: (
            pair[0],
            -(
                (x + r - pair[1]["box"][0] - pair[1]["box"][2]) ** 2
                + (y + b - pair[1]["box"][1] - pair[1]["box"][3]) ** 2
            ),
        ),
        reverse=True,
    )
    nearest_iou, nearest = ranked[0] if ranked else (0.0, None)
    for overlap, item in ranked:
        if item["class"] == label and (
            overlap >= IOU_THRESHOLD
            or (
                coverage(box, item["box"]) >= 0.5
                and sum(coverage(truth["box"], item["box"]) >= 0.5 for truth in frame_truth) >= 2
            )
        ):
            return REASONS[3], nearest_iou, nearest
    if nearest_iou < 0.1:
        return REASONS[0], nearest_iou, nearest
    if nearest_iou >= IOU_THRESHOLD and nearest["class"] != label:
        return REASONS[2], nearest_iou, nearest
    return REASONS[1], nearest_iou, nearest


def frame_rows(tracks):
    rows = defaultdict(list)
    for track in tracks:
        for item in track["boxes"]:
            rows[item["frame"]].append({**item, "id": track["id"], "class": track["class"]})
    return rows


def find_misses(clips, predictions, falcon):
    truth = _observations({clip["id"]: clip["tracks"] for clip in clips})
    inferred = _observations(predictions)
    matched = {
        (frame, track)
        for label, rows in truth.items()
        for frame, _, _, track in _match_observations(rows, inferred[label])
        if track is not None
    }
    misses = []
    for clip in clips:
        clip_id = clip["id"]
        actual = frame_rows(clip["tracks"])
        gemini = frame_rows(predictions[clip_id])
        original = frame_rows(falcon[clip_id])
        for frame, rows in actual.items():
            for row in rows:
                if ((clip_id, frame), (clip_id, row["id"])) in matched:
                    continue
                box, label = row["box"], row["class"]
                height = clip["height"] * (box[3] - box[1])
                size = SIZES[0] if height < 40 else SIZES[1] if height < 100 else SIZES[2]
                reason, overlap, nearest = categorize(box, label, gemini[frame], rows)
                linked = (
                    next((item for item in original[frame] if f"falcon:{item['id']}" == nearest["id"]), None)
                    if nearest and overlap > 0
                    else None
                )
                baseline = linked or max(
                    (item for item in original[frame] if item["class"] == label and iou(box, item["box"]) > 0),
                    key=lambda item: iou(box, item["box"]),
                    default=None,
                )
                misses.append(
                    {
                        "clip": clip_id,
                        "frame": frame,
                        "size": size,
                        "height": height,
                        "reason": reason,
                        "meva": row,
                        "gemini": nearest,
                        "gemini_iou": overlap,
                        "falcon": baseline,
                        "falcon_linked": linked is not None,
                    }
                )
    return misses, len(matched)


def examples(misses, limit=24):
    groups = defaultdict(deque)
    for row in sorted(misses, key=lambda row: (row["frame"], -row["gemini_iou"])):
        groups[row["reason"], row["clip"], row["size"]].append(row)
    selected = []
    keys = sorted(groups, key=lambda key: (len(groups[key]), key))
    while keys and len(selected) < limit:
        for key in keys:
            selected.append(groups[key].popleft())
            if len(selected) >= limit:
                break
        keys = [key for key in keys if groups[key]]
    return selected


def panel(path, truth, gemini, falcon=(), *, focus=None):
    with Image.open(path) as source:
        width, height = source.size
        left, top, right, bottom = 0, 0, width, height
        if focus is not None:
            x, y, r, b = (v * dim for v, dim in zip(focus, (width, height, width, height), strict=True))
            cx, cy = (x + r) / 2, (y + b) / 2
            dx, dy = max(80, (r - x) * 1.3), max(60, (b - y) * 1.1)
            left, top = max(0, int(cx - dx)), max(0, int(cy - dy))
            right, bottom = min(width, int(cx + dx + 1)), min(height, int(cy + dy + 1))
        crop = source.convert("RGB").crop((left, top, right, bottom))
    size = (620, 420) if focus is not None else (1280, 840)
    image = ImageOps.contain(crop, size)
    sx, sy = image.width / crop.width, image.height / crop.height
    draw = ImageDraw.Draw(image)
    for rows, color, dashed in zip(
        (gemini, truth, falcon), (COLORS[1], COLORS[0], COLORS[2]), (False, False, True), strict=True
    ):
        for row in rows:
            x, y, r, b = row["box"]
            x, r = (x * width - left) * sx, (r * width - left) * sx
            y, b = (y * height - top) * sy, (b * height - top) * sy
            if dashed:
                for a in range(max(0, int(x)), min(image.width, int(r)), 12):
                    for h in (y, b):
                        draw.line((a, h, min(a + 6, r), h), fill=color, width=2)
                for a in range(max(0, int(y)), min(image.height, int(b)), 12):
                    for v in (x, r):
                        draw.line((v, a, v, min(a + 6, b)), fill=color, width=2)
            else:
                draw.rectangle((x, y, r, b), outline=color, width=2 if focus is None else 3)
    return image


def img_tag(image, alt):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=84, optimize=True)
    return f'<img alt="{escape(alt)}" src="data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}">'


def write_gallery(manifest, predictions, falcon, output):
    clips = json.loads(manifest.read_text())["clips"]
    misses, matched = find_misses(clips, predictions, falcon)
    counts = Counter((row["clip"], row["size"], row["reason"]) for row in misses)
    n = matched + len(misses)
    by_id = {clip["id"]: clip for clip in clips}
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        "<title>Where Gemini missed MEVA boxes</title>",
        """<style>
        body{font:16px/1.5 system-ui,sans-serif;margin:24px auto;padding:0 20px;max-width:1280px;background:#10141d;color:#f0f2f6}
        table{border-collapse:collapse}th,td{padding:4px 12px;border-bottom:1px solid #4c566d;text-align:left}
        img{width:100%;display:block;background:#080b13}figure{margin:0;background:#1e2634;border-radius:8px;overflow:hidden}
        figcaption{padding:10px 14px}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:14px}
        .full{grid-template-columns:1fr}.table{overflow:auto}a{color:#b2d3ff}</style>""",
        f"<h1>Where Gemini missed MEVA boxes</h1><p>Fixed Falcon + ByteTrack draft, after Gemini Neon edits: "
        f"<strong>{matched}/{n} matched ({matched / n:.2%})</strong>; {len(misses)} missed. "
        "A match needs the same class and IoU ≥ 0.5, with one prediction per annotation.</p>",
        f'<p><b style="color:{COLORS[0]}">Green: MEVA.</b> <b style="color:{COLORS[1]}">Magenta: Gemini draft.</b> '
        f'<b style="color:{COLORS[2]}">Dashed yellow: original Falcon if available.</b> '
        "The draft includes unchanged Falcon boxes. A Gemini candidate may lie outside the crop.</p>",
        "<p>Reasons are diagnostic, not ground truth about the model’s intent. Duplicate/merged means a same-class "
        "candidate could match at IoU ≥ 0.5 but was assigned elsewhere, or covers at least half of two MEVA boxes. "
        "Otherwise, class mismatch means a wrong-class box reaches IoU 0.5; loose or partial means the best overlap "
        "is at least 0.1 but does not qualify as a match; no overlap means best IoU below 0.1.</p>",
        '<h2>All misses</h2><div class="table"><table><thead><tr><th>Clip</th><th>Height</th>',
        *[f"<th>{reason}</th>" for reason in REASONS],
        "<th>Total</th></tr></thead><tbody>",
    ]
    for clip_id in by_id:
        for size in SIZES:
            values = [counts[clip_id, size, reason] for reason in REASONS]
            parts.append(
                f"<tr><td>{escape(clip_id[-4:])}</td><td>{escape(size)}</td>"
                + "".join(f"<td>{v}</td>" for v in (*values, sum(values)))
                + "</tr>"
            )
    parts.extend(("</tbody></table></div>", '<h2 id="examples">Example crops</h2><section>'))
    for row in examples(misses):
        clip = by_id[row["clip"]]
        frame = clip["frames"][row["frame"]]
        meva, candidate, baseline = (row[key] for key in ("meva", "gemini", "falcon"))
        image = panel(
            manifest.parent / frame["file"],
            [meva],
            [candidate] if candidate else [],
            [baseline] if baseline else [],
            focus=meva["box"],
        )
        info = (
            f"{clip['id'][-4:]} · keyframe {row['frame']} (source {frame['source_frame']}) · "
            f"{meva['class']}, {row['height']:.0f} px · {row['reason']}"
        )
        overlap = f"Gemini {candidate['class']} IoU {row['gemini_iou']:.2f}" if candidate else "No Gemini box"
        if baseline:
            overlap += f" · {'Linked' if row['falcon_linked'] else 'Nearest same-class'} Falcon IoU "
            overlap += f"{iou(meva['box'], baseline['box']):.2f}"
        parts.append(
            f"<figure>{img_tag(image, info)}<figcaption><b>{escape(info)}</b><br>{escape(overlap)}</figcaption></figure>"
        )
    parts.append('</section><h2 id="overlays">Full-frame overlays</h2><section class="full">')
    for camera in ("G336", "G339"):
        clip = next(clip for clip in clips if clip["id"].endswith(camera))
        by_frame = Counter(row["frame"] for row in misses if row["clip"] == clip["id"])
        best = max(by_frame, key=by_frame.get, default=0)
        frame = clip["frames"][best]
        actual, inferred = frame_rows(clip["tracks"])[best], frame_rows(predictions[clip["id"]])[best]
        image = panel(manifest.parent / frame["file"], actual, inferred)
        info = f"{camera} · keyframe {best} (source {frame['source_frame']}) · {len(actual)} MEVA / {len(inferred)} Gemini"
        parts.append(f"<figure>{img_tag(image, info)}<figcaption>{escape(info)}</figcaption></figure>")
    parts.append(
        '</section><p>Footage and annotations: <a href="https://mevadata.org/">MEVA KF1 (Kitware and IARPA)</a>, '
        '<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Images are cropped and overlaid.</p></html>'
    )
    output.write_text("\n".join(parts))
    output.with_suffix(".json").write_text(
        json.dumps({"matched": matched, "total": n, "misses": misses}, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description="Render a MEVA fixed-draft miss gallery")
    for name in ("data", "predictions", "baseline", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    clips = json.loads(args.data.read_text())["clips"]
    baseline = {
        clip["id"]: json.loads((args.baseline / clip["id"] / "prediction.json").read_text())["tracks"]
        for clip in clips
    }
    write_gallery(args.data, json.loads(args.predictions.read_text()), baseline, args.output)


if __name__ == "__main__":
    main()
