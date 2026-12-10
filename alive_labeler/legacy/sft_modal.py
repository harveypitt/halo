import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import modal
from scipy.optimize import linear_sum_assignment

from alive_labeler.metrics import iou
from alive_labeler.sft_dataset import atomic_json, clip_inputs, dataset_sources, load
from alive_labeler.sft_trial import REVIEW_THRESHOLD, Detector
from alive_labeler.tile_sweep import RT_CHECKPOINT, RT_REVISION

CONCURRENCY = 16
TIMEOUT = 60
STARTUP_TIMEOUT = 20
IDLE_TIMEOUT = 2
ATTEMPT_MILLS = 24
BUDGET_MILLS = 15_000

app = modal.App("meva-sft-detection", include_source=False)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("torch==2.9.1", "torchvision==0.24.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==4.57.1", "pillow", "pyyaml", "scipy")
    .run_commands(
        "python -c 'from huggingface_hub import snapshot_download; "
        f'snapshot_download("{RT_CHECKPOINT}", revision="{RT_REVISION}", '
        'allow_patterns=["*.json", "*.safetensors"])\''
    )
    .env({"HF_HUB_OFFLINE": "1"})
    .add_local_python_source("alive_labeler")
)


@app.cls(
    image=image,
    gpu="T4",
    cpu=4,
    memory=4096,
    max_containers=CONCURRENCY,
    timeout=TIMEOUT,
    startup_timeout=STARTUP_TIMEOUT,
    scaledown_window=IDLE_TIMEOUT,
    retries=0,
)
class ClipDetector:
    @modal.enter()
    def warm(self):
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            raise RuntimeError("Modal detector requires CUDA")
        self.detector = Detector()
        _ = self.detector.predict

    @modal.method()
    def detect(self, job):
        cid, clip, frames = job
        started = monotonic()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / f"{index}.jpg" for index in range(len(frames))]
            for path, contents in zip(paths, frames, strict=True):
                path.write_bytes(contents)
            raw = self.detector(paths)
        return cid, clip, raw, monotonic() - started


def local_job(root, cid):
    clip, paths, _ = clip_inputs(root, cid, None, None, None)
    return cid, clip, [path.read_bytes() for path in paths]


def compare_checkpoint(cpu, clip, raw):
    if clip != cpu["clip"]:
        raise ValueError("Clip annotation differs from CPU checkpoint")

    def groups(proposals):
        result = defaultdict(list)
        for proposal in proposals:
            (box,) = proposal["boxes"]
            if box["score"] >= REVIEW_THRESHOLD:
                result[box["frame"], proposal["class"]].append(box)
        return result

    expected, actual = groups(cpu["raw"]), groups(raw)
    count = sum(map(len, expected.values()))
    if not count or {k: len(v) for k, v in expected.items()} != {k: len(v) for k, v in actual.items()}:
        raise ValueError(f"CPU/GPU counts at {REVIEW_THRESHOLD:.2f} differ by class or frame")
    min_iou, max_score_delta = 1.0, 0.0
    for key, boxes in expected.items():
        peers = actual[key]
        overlaps = [[iou(box["box"], peer["box"]) for peer in peers] for box in boxes]
        left, right = linear_sum_assignment(overlaps, maximize=True)
        for i, j in zip(left, right, strict=True):
            min_iou = min(min_iou, overlaps[i][j])
            max_score_delta = max(max_score_delta, abs(boxes[i]["score"] - peers[j]["score"]))
    if min_iou < 0.99 or max_score_delta > 0.005:
        raise ValueError(f"CPU/GPU parity failed: minimum IoU {min_iou:.6f}, max score delta {max_score_delta:.6f}")
    return {"proposals": count, "min_iou": min_iou, "max_score_delta": max_score_delta}


def save_detection(root, cid, clip, raw, frames):
    checkpoint = root / "detections" / f"{cid}.json"
    if checkpoint.is_file():
        return False
    if clip["id"] != cid or len(frames) != len(clip["frames"]) or not frames:
        raise ValueError(f"Incomplete Modal response for {cid}")
    directory = root / "modal-frames" / cid
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"{index:03}.jpg" for index in range(len(frames))]
    for path, data in zip(paths, frames, strict=True):
        path.write_bytes(data)
    atomic_json(checkpoint, {"clip": clip, "raw": raw, "frames": list(map(str, paths))})
    return True


def reserve_attempts(ledger, count):
    state = load(ledger) if ledger.is_file() else {"attempts": 0}
    state["attempts"] += count
    state["reserved_mills"] = state["attempts"] * ATTEMPT_MILLS
    if state["reserved_mills"] > BUDGET_MILLS:
        raise ValueError("Modal attempt reserve would exceed $15")
    atomic_json(ledger, state)
    return state["reserved_mills"] / 1000


@app.local_entrypoint()
def main(index: str, output: str, smoke_ids: str = ""):
    if not (os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET")):
        raise ValueError("Provision the Modal token pair before running this app")
    root = Path(output).resolve()
    sources = dataset_sources(Path(index), Path(__file__).with_name("meva_camera_split.json"))
    if load(root / "sources.json") != sources:
        raise ValueError("Modal source selection differs from the local detection manifest")
    ordered = [cid for pair in zip_longest(*sources.values()) for cid in pair if cid]
    parity = root / "modal-parity.json"
    worker = ClipDetector()
    ledger = root / "modal-budget.json"
    if smoke_ids:
        ids = smoke_ids.split(",")
        if len(ids) != 2 or len(set(ids)) != 2 or any(cid not in ordered for cid in ids):
            raise ValueError("Provide two distinct eligible clips with existing CPU checkpoints")
        cpu = {cid: load(root / "detections" / f"{cid}.json") for cid in ids}
        jobs = [(cid, data["clip"], [Path(p).read_bytes() for p in data["frames"]]) for cid, data in cpu.items()]
        reserve_attempts(ledger, len(jobs))
        results = {}
        for cid, clip, raw, seconds in worker.detect.map(jobs, order_outputs=False):
            results[cid] = {**compare_checkpoint(cpu[cid], clip, raw), "worker_seconds": seconds}
        atomic_json(parity, results)
        print(results, flush=True)  # noqa: T201
        return
    if not parity.is_file() or len(load(parity)) != 2:
        raise ValueError("Compare two GPU clips with CPU checkpoints before bulk detection")
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        pending = [cid for cid in ordered if not (root / "detections" / f"{cid}.json").is_file()]
        for chunk in batched(pending, CONCURRENCY):
            jobs = list(pool.map(lambda cid: local_job(root, cid), chunk))
            frames = {cid: images for cid, _, images in jobs}
            reserved = reserve_attempts(ledger, len(jobs))
            errors = []
            for result in worker.detect.map(jobs, order_outputs=False, return_exceptions=True):
                if isinstance(result, Exception):
                    errors.append(str(result))
                    continue
                cid, clip, raw, seconds = result
                if not save_detection(root, cid, clip, raw, frames[cid]):
                    continue
                print(f"detected {cid} in {seconds:.1f}s on Modal; reserved ${reserved:.3f}", flush=True)  # noqa: T201
            if errors:
                raise RuntimeError(f"Modal chunk failed; completed checkpoints preserved: {errors}")
