import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

from alive_labeler.sft_dataset import DatasetVerifier
from alive_labeler.sft_remove_context import audit_proposals
from alive_labeler.sft_remove_verify import PROMPT, context_keyframes, verify_track
from alive_labeler.sft_trial import TEACHER, empty_answer, load

CONTEXT = "Image 1 is the full keyframe. Image 2 zooms in on the same box. "
ANSWER = " Objects entirely outside do not count. If unsure, answer yes. Answer only yes or no."
VEHICLE = (
    CONTEXT + "Is any part of a car, van, truck, bus, motorbike or bicycle visible inside the outlined box, "
    "including parked or partly hidden ones?" + ANSWER
)
PERSON = CONTEXT + "Is any part of a person visible inside the outlined box, even if partly hidden?" + ANSWER
CHECKS = {"vehicle": VEHICLE, "person": PERSON, "sample-1": PROMPT, "sample-2": PROMPT}
ARMS = {
    "original": (),
    "vehicle": ("vehicle",),
    "vehicle_and_person": ("vehicle", "person"),
    "sampled_twice": ("sample-1", "sample-2"),
}


def decisions(checks):
    return {arm: all(checks[name] == "no" for name in ("original", *names)) for arm, names in ARMS.items()}


def evaluate(proposals, labels, ledger, verify, workers):
    def review_dir(clip, track):
        return Path("review") / clip / "remove-check" / track["id"]

    def check(proposal):
        item, clip, frames, track = proposal
        directory = review_dir(clip, track)
        checks = {"original": "no"}
        records = {}
        for name, prompt in CHECKS.items():
            checks[name], records[name] = verify_track(
                verify, frames, track, verify.root / name / directory, prompt=prompt
            )
        return {"id": item, "human": labels[item], "remove": decisions(checks), "checks": records}

    # Validate every baseline before making paid requests.
    for _, clip, _, track in proposals:
        directory = review_dir(clip, track)
        for row in context_keyframes(track):
            i = row["frame"]
            keys = [str(directory / f"{i}-{suffix}.jpg") for suffix in ("full", "crop")]
            record = ledger[keys[0]]
            if (
                record["images"] != keys
                or record["prompt"] != PROMPT
                or record["verifier_model"] != TEACHER
                or record["finish"] != "stop"
                or empty_answer(record["text"]) is not True
                or record["answer"] is not True
            ):
                raise ValueError(f"Original Remove does not match ledger: {keys[0]}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(check, proposals))


class SecondOpinionVerifier(DatasetVerifier):
    def __init__(self, budget, root):
        super().__init__(budget, root)
        complete = self.complete
        sampled = partial(complete, temperature=0.35)
        self.complete = lambda content, **kwargs: (sampled if content[0]["text"] == PROMPT else complete)(
            content, **kwargs
        )


def main():
    parser = argparse.ArgumentParser(description="A/B test conservative Remove checks on a human-reviewed audit")
    for name in ("dataset", "audit", "answers", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--budget", type=float, default=0.9)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not 0 < args.budget <= 0.9 or args.workers < 1 or args.output.resolve().is_relative_to(args.dataset.resolve()):
        parser.error("Use a separate output directory, positive workers and a budget no higher than $0.90")
    with ZipFile(args.audit) as archive:
        items = json.loads(archive.read("_annotations.coco.json"))["images"]
    returned = load(args.answers)["results"]
    answers = {r["id"]: r for r in returned if r["audit_type"] == "remove"}
    proposals = list(audit_proposals(args.dataset, items, load(args.dataset / "export-config.json")["threshold"]))
    tags = {i["id"]: dict(tag.split(":", 1) for tag in i["extra"]["user_tags"]) for i in items}
    if (
        not proposals
        or {p[0] for p in proposals} != answers.keys()
        or any(
            answer["answer"] not in ("agree", "disagree", "unsure", None)
            or any(answer[k] != v for k, v in tags[i].items())
            for i, answer in answers.items()
        )
    ):
        parser.error("Human results do not match the sampled Remove proposals")
    with (args.dataset / "verification.jsonl").open() as stream:
        ledger = {r["images"][0]: r for r in map(json.loads, stream)}
    args.output.mkdir(parents=True, exist_ok=True)
    verify = SecondOpinionVerifier(args.budget, args.output)
    start = monotonic()
    results = evaluate(proposals, {i: r["answer"] for i, r in answers.items()}, ledger, verify, args.workers)
    summary = {
        arm: {
            label: dict(Counter("remove" if r["remove"][arm] else "veto" for r in results if r["human"] == label))
            for label in ("agree", "disagree", "unsure")
        }
        for arm in ARMS
    }
    report = {"usd": verify.spent, "seconds": monotonic() - start, "summary": summary}
    (args.output / "results.json").write_text(json.dumps({**report, "results": results}, indent=2) + "\n")
    print(json.dumps(report, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
