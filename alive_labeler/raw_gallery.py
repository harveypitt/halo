import argparse
import json
from html import escape
from pathlib import Path

from alive_labeler.metrics import iou
from alive_labeler.miss_gallery import COLORS, frame_rows, img_tag, panel


def write_gallery(manifest, arms, output):
    data = json.loads(manifest.read_text())
    clip = next(c for c in data["clips"] if c["id"].endswith("G336"))
    truth = frame_rows(clip["tracks"])
    available = {}
    for label, directory in arms.items():
        path = directory / (clip["id"] + ".json")
        if path.exists():
            available[label] = frame_rows(json.loads(path.read_text())["raw"])
    unavailable = ", ".join(label for label in arms if label not in available)
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">',
        "<title>G336 · Small-person grounding</title>",
        "<style>body{font:16px system-ui;background:#10141d;color:#fff;margin:24px}"
        "section{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}"
        "figure{margin:0;background:#222a38;padding:10px}img{width:100%;display:block;image-rendering:auto}"
        "figcaption{padding-top:6px}</style>",
        "<h1>G336 · Small-person grounding</h1>",
        f'<p><b style="color:{COLORS[0]}">Green: MEVA.</b> '
        f'<b style="color:{COLORS[1]}">Magenta: nearest same-class model box.</b> '
        "Each group shows the same original crop for each arm, before ByteTrack. Boxes outside the crop are not visible. "
        "IoU here describes the best candidate for this example, not one-to-one assignment.</p>",
    ]
    if unavailable:
        parts.append(f"<p>No predictions available: {escape(unavailable)}.</p>")
    for frame, rows in sorted(truth.items()):
        people = []
        for row in rows:
            box = row["box"]
            height = (box[3] - box[1]) * clip["height"]
            if row["class"] != "person" or height >= 40:
                continue
            matches = {}
            for label, model in available.items():
                candidates = [item for item in model[frame] if item["class"] == "person"]
                best = max(candidates, key=lambda item: iou(box, item["box"]), default=None)
                overlap = iou(box, best["box"]) if best else 0
                matches[label] = (overlap, best)
            overlaps = [overlap for overlap, _ in matches.values()]
            spread = max(overlaps, default=0) - min(overlaps, default=0)
            people.append((spread, height, row, matches))
        if not people:
            continue
        _, height, row, matches = max(people, key=lambda item: (item[0], -item[1]))
        source = clip["frames"][frame]
        parts.append(f"<h2>Keyframe {frame} · {height:.0f} px person</h2><section>")
        for label, (overlap, best) in matches.items():
            crop = panel(manifest.parent / source["file"], [row], [best] if best else [], focus=row["box"])
            description = f"{label} · IoU {overlap:.2f}" if best else f"{label} · no person prediction"
            parts.append(
                f"<figure>{img_tag(crop, description)}<figcaption>{escape(description)}</figcaption></figure>"
            )
        parts.append("</section>")
    output.write_text("\n".join([*parts, "</html>"]))


def main():
    parser = argparse.ArgumentParser(description="Compare raw model grounding on G336 small people")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", nargs=2, metavar=("LABEL", "TRACE_DIRECTORY"), action="append", required=True)
    args = parser.parse_args()
    write_gallery(args.data, {label: Path(path) for label, path in args.arm}, args.output)


if __name__ == "__main__":
    main()
