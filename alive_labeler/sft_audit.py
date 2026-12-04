import argparse
import base64
import io
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import islice
from pathlib import Path
from random import Random
from zipfile import ZipFile

from PIL import Image

from alive_labeler.pilot import TEACHER
from alive_labeler.raw_benchmark import tracked
from alive_labeler.sft_trial import REVIEW_THRESHOLD, at_threshold, load, size_band
from alive_labeler.track_activity import area

VERDICTS = {"remove": "remove", "empty_add": "nothing-missing"}
TILE_PROMPT = "Image 1 shows an enlarged tile with numbered proposals."


@dataclass(frozen=True)
class Decision:
    split: str
    clip: str
    offset: int
    kind: str
    band: str

    @property
    def camera(self):
        return self.clip.rsplit(".", 1)[1]


def legacy_decision(row, bands):
    user, assistant = json.loads(row["conversation"])
    target = json.loads(assistant["content"])
    prompt = user["content"][0]["text"]
    if target == {"decision": "remove"}:
        match = re.match(r"Review T(\d+), proposed class ", prompt)
        if not match:
            raise ValueError("Legacy remove row has no track ID")
        return "remove", bands()[int(match[1]) - 1]
    if target == [] and prompt.startswith(TILE_PROMPT):
        return "empty_add", "n/a"
    return None, None


def iter_decisions(root, sources):
    for split, clips in sources.items():
        for cid in sorted(clips):
            yield from clip_decisions(root, split, cid)


def clip_decisions(root, split, cid):
    file = root / split / f"{cid}.jsonl"
    if load(file.with_suffix(".json")).get("verifier_model", TEACHER) != TEACHER:
        raise ValueError(f"Not verified with {TEACHER}: {cid}")

    @cache
    def bands():
        payload = load(root / "detections" / f"{cid}.json")
        tracks = tracked(
            at_threshold(payload["raw"], REVIEW_THRESHOLD), len(payload["frames"]), preserve_unmatched=True
        )
        return [size_band(max(track["boxes"], key=area)["box"], payload["clip"]["height"]) for track in tracks]

    with file.open("rb") as shard:
        while line := shard.readline():
            row = json.loads(line)
            meta = row.get("metadata")
            kind, band = (meta["type"], meta["size_band"]) if meta else legacy_decision(row, bands)
            if kind in VERDICTS:
                yield Decision(split, cid, shard.tell() - len(line), kind, band)


def round_robin(groups, rng):
    queues = list(groups)
    rng.shuffle(queues)
    while queues:
        remaining = []
        for queue in queues:
            try:
                yield next(queue)
            except StopIteration:
                continue
            remaining.append(queue)
        queues = remaining


def sample(decisions, per_type=150, seed=27):
    strata = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in decisions:
        strata[row.kind][row.band][row.camera].append(row)
    rng = Random(seed)
    selected = []
    for kind in VERDICTS:
        bands = []
        for _, cameras in sorted(strata[kind].items()):
            for _, bucket in sorted(cameras.items()):
                rng.shuffle(bucket)
            bands.append(round_robin((iter(bucket) for _, bucket in sorted(cameras.items())), rng))
        picks = list(islice(round_robin(bands, rng), per_type))
        if len(picks) != per_type:
            raise ValueError(f"Need {per_type} {kind} decisions; only {len(picks)} available")
        selected.extend(picks)
    rng.shuffle(selected)
    return selected


def audit_image(root, decision):
    file = root / decision.split / f"{decision.clip}.jsonl"
    with file.open("rb") as shard:
        shard.seek(decision.offset)
        conversation = json.loads(json.loads(shard.readline())["conversation"])
    images = [
        Image.open(io.BytesIO(base64.b64decode(part["image"].split(",", 1)[1]))).convert("RGB")
        for part in conversation[0]["content"]
        if part["type"] == "image"
    ]
    first, second = images
    if decision.kind == "remove":
        return second
    composite = Image.new("RGB", (first.width + second.width, max(first.height, second.height)), "#181818")
    composite.paste(first, (0, 0))
    composite.paste(second, (first.width, 0))
    return composite


def write_package(root, output, decisions, seed=27):
    entries = []
    with ZipFile(output, "x") as archive:
        for number, decision in enumerate(decisions, 1):
            name = f"audit-{number:03d}.jpg"
            image = audit_image(root, decision)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=94)
            archive.writestr(f"images/{name}", buffer.getvalue())
            tags = {
                "audit_type": decision.kind,
                "qwen_verdict": VERDICTS[decision.kind],
                "camera": decision.camera,
                "clip": decision.clip,
                "size_band": decision.band,
                "split": decision.split,
            }
            entries.append(
                {
                    "id": number,
                    "file_name": name,
                    "width": image.width,
                    "height": image.height,
                    "extra": {
                        "user_tags": [f"{key}:{value}" for key, value in tags.items()],
                        "clip": decision.clip,
                        "source_offset": decision.offset,
                    },
                }
            )
        coco = {
            "info": {"description": "MEVA Qwen decision audit", "seed": seed, "verifier_model": TEACHER},
            "images": entries,
            "annotations": [],
            "categories": [],
        }
        archive.writestr("_annotations.coco.json", json.dumps(coco, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Sample verified decisions for independent human review")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = load(args.dataset / "metrics.json")
    sources = load(args.dataset / "sources.json")
    if metrics["verifier_model"] != TEACHER or any(
        metrics[split]["completed_clips"] != len(clips) for split, clips in sources.items()
    ):
        parser.error("audit requires completed Qwen export")
    decisions = sample(iter_decisions(args.dataset, sources))
    write_package(args.dataset, args.output, decisions)
    for kind in VERDICTS:
        group = [row for row in decisions if row.kind == kind]
        print(  # noqa: T201
            f"{kind}: {len(group)} examples on {len({row.camera for row in group})} cameras; "
            f"bands={dict(Counter(row.band for row in group))}"
        )
    print(args.output)  # noqa: T201


if __name__ == "__main__":
    main()
