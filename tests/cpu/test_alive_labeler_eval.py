import base64
import io
import json
import shutil
import subprocess
import sys
from collections import Counter
from urllib.error import HTTPError
from zipfile import ZipFile

import pytest
from datasets import Dataset, DatasetDict, load_from_disk
from PIL import Image

from alive_labeler.budget import check_router_budget, openrouter_cost
from alive_labeler.coco_export import export_coco
from alive_labeler.eval import evaluate
from alive_labeler.falcon import Detection, FalconRequestError, falcon_detector, run_falcon
from alive_labeler.falcon_grid import recall as grid_recall
from alive_labeler.falcon_grid import regions as grid_regions
from alive_labeler.handlabel_frames import select_clips
from alive_labeler.metrics import score, score_events, track_motion
from alive_labeler.meva import (
    ANNOTATION_REVISION,
    activity_anchor,
    extract_keyframes,
    load_events,
    load_tracks,
    video_dimensions,
)
from alive_labeler.miss_gallery import categorize
from alive_labeler.pilot import no_teacher_route, review_usage
from alive_labeler.raw_benchmark import collect, stitch, tiles, tracked
from alive_labeler.raw_benchmark import run as run_raw_benchmark
from alive_labeler.raw_qwen import completion, decode_boxes, mean_best_iou, predict_clip
from alive_labeler.sft_audit import Decision, clip_decisions, sample, write_package
from alive_labeler.sft_audit_reviewer import overview as audit_overview
from alive_labeler.sft_audit_reviewer import remove_view, review_items, review_page, tile_location, tile_view
from alive_labeler.sft_dataset import (
    DatasetVerifier,
    clip_rows,
    configure_export,
    dataset_sources,
    export_pending,
    export_splits,
)
from alive_labeler.sft_full_frame import (
    ROW_FORMAT,
    full_frame_search,
    proposal_inputs,
    search_inputs,
    visible_activities,
)
from alive_labeler.sft_remove_second_opinion import PERSON, VEHICLE, decisions
from alive_labeler.sft_remove_verify import verify_track as verify_remove_context
from alive_labeler.sft_trial import (
    activity_targets,
    add_candidates,
    add_inputs,
    added_tracks,
    apply_targets,
    balanced,
    empty_answer,
    empty_indices,
    halo_row,
    observation_targets,
    review_volume,
    threshold_sweep,
    track_targets,
)
from alive_labeler.sft_vehicle_filter import stage_training_dataset
from alive_labeler.tile_sweep import (
    local_box,
    pad_for_stride,
    predict_gemma,
    predict_qwen,
    regions,
    size_groups,
    summarize,
)
from alive_labeler.track_activity import (
    activity_answer,
    actor_events,
    box_metrics,
    review_answer,
    run_clip,
    track_weights,
)


def test_vehicle_training_stage_reuses_train_and_selects_eval_rows(tmp_path):
    source = tmp_path / "dataset"
    DatasetDict(
        train=Dataset.from_dict({"row": list(range(8665))}),
        validation=Dataset.from_dict({"row": list(range(256))}),
    ).save_to_disk(str(source))
    indices = list(range(255, 0, -2))
    (tmp_path / "eval-indices.json").write_text(json.dumps({"validation_indices": indices}))
    target = tmp_path / "stage"
    stage_training_dataset(tmp_path, target)

    staged = load_from_disk(str(target))
    assert len(staged["train"]) == 8665
    assert list(staged["validation"]["row"]) == indices
    train_arrow = next((source / "train").glob("*.arrow"))
    assert (target / "train" / train_arrow.name).samefile(train_arrow)


def test_qwen_audit_samples_by_type_band_and_camera():
    population = [
        Decision("train", f"clip.G{camera}", offset, kind, band)
        for kind, bands in (("remove", ("<40", "≥100")), ("empty_add", ("n/a",)))
        for band in bands
        for camera in range(2)
        for offset in range(12)
    ]
    picks = sample(population, per_type=4)
    assert picks == sample(population, per_type=4, seed=27)
    assert len(picks) == len(set(picks)) == 8
    assert len({(p.kind, p.band, p.camera) for p in picks}) == 6
    with pytest.raises(ValueError, match="empty_add"):
        sample([p for p in population if p.kind == "remove"], per_type=4)


def test_qwen_audit_exports_dashboard_coco_tags(tmp_path):
    split = tmp_path / "validation"
    split.mkdir()
    clip = "clip.G421"
    (split / f"{clip}.json").write_text("{}")
    tile, context = tmp_path / "tile.jpg", tmp_path / "context.jpg"
    Image.new("RGB", (32, 30)).save(tile)
    Image.new("RGB", (64, 48)).save(context)
    rows = [
        halo_row("Review activities", (tile, context), []),
        halo_row("Image 1 shows an enlarged tile with numbered proposals.", (tile, context), []),
    ]
    (split / f"{clip}.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    decisions = list(clip_decisions(tmp_path, "validation", clip))
    assert len(decisions) == 1
    assert decisions[0].kind == "empty_add"
    output = tmp_path / "audit.zip"
    write_package(tmp_path, output, decisions)
    with ZipFile(output) as archive:
        coco = json.loads(archive.read("_annotations.coco.json"))
        [item] = coco["images"]
        assert item["file_name"] == "audit-001.jpg"
        assert item["extra"]["user_tags"] == [
            "audit_type:empty_add",
            "qwen_verdict:nothing-missing",
            "camera:G421",
            "clip:clip.G421",
            "size_band:n/a",
            "split:validation",
        ]
        with Image.open(io.BytesIO(archive.read("images/audit-001.jpg"))) as image:
            assert image.size == (96, 48)


def test_qwen_audit_reviewer_matches_pair_and_preserves_context(tmp_path):
    def uri(data):
        return "data:image/jpeg;base64," + base64.b64encode(data).decode()

    for i in (0, 1):
        (tmp_path / f"add-{i}-3-tile.jpg").write_bytes(b"same tile")
        (tmp_path / f"add-{i}-3-frame.jpg").write_bytes(f"context-{i}".encode())
    assert tile_location(tmp_path, [uri(b"same tile"), uri(b"context-1")]) == (1, 3)
    frame = Image.new("RGB", (240, 180), (80, 80, 80))
    box = (0.25, 0.25, 0.5, 0.5)
    crop = remove_view(frame, box)
    overview = audit_overview(frame, box)
    tile, size = tile_view(frame, (0, 0, 120, 80))
    assert size == (120, 80)
    for data, dimensions in ((crop, (120, 89)), (overview, (240, 180)), (tile, size)):
        with Image.open(io.BytesIO(base64.b64decode(data.split(",", 1)[1]))) as image:
            assert image.size == dimensions
            assert image.format == "JPEG"
            image.load()
            if data == tile:
                assert all(low == high for low, high in image.getextrema())


def test_qwen_audit_reviewer_preserves_legacy_storage_and_isolates_new_cutoff(tmp_path):
    legacy = 'const storageKey = "meva-qwen-seed27-audit-v1";'
    assert legacy in review_page(tmp_path, [])
    (tmp_path / "export-config.json").write_text(json.dumps({"threshold": 0.30}))
    page = review_page(tmp_path, [])
    assert legacy not in page
    assert 'const storageKey = "meva-qwen-seed27-audit-cutoff-0.3-v1";' in page


def test_qwen_audit_reviewer_reconstructs_new_search_window(tmp_path):
    frame = tmp_path / "input.jpg"
    Image.new("RGB", (240, 180)).save(frame)
    clip = {"width": 240, "height": 180, "frames": [{}], "tracks": []}
    raw = [{"class": "person", "boxes": [{"frame": 0, "score": 0.6, "box": [0.4, 0.4, 0.6, 0.6]}]}]
    _, [row], _ = full_frame_search(clip, raw, 0.30, {})
    prompt, paths = search_inputs([frame], tmp_path, row)
    (tmp_path / "detections").mkdir()
    (tmp_path / "detections" / "clip.json").write_text(json.dumps({"raw": raw, "clip": clip, "frames": [str(frame)]}))
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "clip.jsonl").write_text(json.dumps(halo_row(prompt, paths, [])) + "\n")
    item = {
        "id": 1,
        "extra": {"clip": "clip", "source_offset": 0, "user_tags": ["audit_type:empty_add", "split:train"]},
    }
    [review] = review_items(tmp_path, [item], 0.30)
    assert review["search_window"]
    [view] = review["views"]
    assert view["size"] == (row["region"][2] - row["region"][0], row["region"][3] - row["region"][1])
    assert view["boxes"][0] == pytest.approx([0.25, 0.25, 0.75, 0.75], abs=0.02)


BOX = [0.1, 0.1, 0.3, 0.3]
OTHER = [0.5, 0.5, 0.8, 0.8]


def test_falcon_grid_native_geometry_cutoff_and_recall():
    regions = grid_regions(1920, 1080)
    assert len(regions) == 9
    assert regions[:3] == [(0, 0, 768, 432), (576, 0, 1344, 432), (1152, 0, 1920, 432)]
    assert regions[-1] == (1152, 648, 1920, 1080)
    clip = {
        "id": "G336",
        "width": 1920,
        "height": 1080,
        "tracks": [
            {
                "id": str(i),
                "class": "person",
                "boxes": [{"frame": 0, "box": [x / 1920, 0, (x + 30) / 1920, 20 / 1080]}],
            }
            for i, x in enumerate((600, 650))
        ],
    }
    rows = [
        {
            "frame": 0,
            "region": region,
            "image_width": 768,
            "image_height": 432,
            "masks": [{"bbox": [600 - region[0], 0, 630 - region[0], 20]}],
        }
        for region in regions[:2]
    ]
    rows[1]["masks"].append({"bbox": [74, 0, 104, 20], "score": 0.49})
    assert grid_recall(clip, rows) == {
        "boxes": 3,
        "small_matched": 2,
        "small_total": 2,
        "all_matched": 2,
        "all_total": 2,
    }
    assert grid_recall(clip, rows, cutoff=0.5, nms=True) == {
        "boxes": 1,
        "small_matched": 1,
        "small_total": 2,
        "all_matched": 1,
        "all_total": 2,
    }


def test_raw_tiles_preserve_resolution_and_gemini_geometry(tmp_path):
    path = tmp_path / "frame.jpg"
    Image.new("RGB", (200, 100)).save(path)

    def complete(content):
        encoded = content[1]["image_url"]["url"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as crop:
            assert crop.size == (115, 58)
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '[{"label":"person","box_2d":[200,100,800,300]}]'},
                }
            ]
        }

    result, trace = collect(path, 1, {"person": "human"}, "gemini", "tile", complete)
    assert len(trace) == len(result) == 4
    assert tuple(trace[3]["region"]) == tiles(200, 100)[3]
    assert result[-1]["boxes"][0] == {"frame": 1, "box": pytest.approx([0.4825, 0.536, 0.5975, 0.884])}


def test_raw_stitch_suppresses_only_cross_tile_same_class_duplicates():
    def box(label, x, right):
        return {"class": label, "boxes": [{"box": [x, 0.2, right, 0.5], "frame": 0}]}

    left = [box("person", 0.8, 1.0)]
    right = [box("person", 0.06, 0.28), box("person", 0.08, 0.25), box("bike", 0.06, 0.28)]
    result = stitch([((0, 0, 60, 100), left), ((40, 0, 100, 100), right)], 100, 100)
    assert [row["class"] for row in result] == ["person", "person", "bike"]
    assert result[0]["boxes"][0]["box"] == pytest.approx([0.448, 0.2, 0.55, 0.5])


def test_sweep_scored_stitch_keeps_high_confidence_box_at_crop_edge():
    strong = local_box("person", [85, 20, 100, 40], (100, 100), 0, 0.9)
    weak = local_box("person", [5, 20, 23, 40], (100, 100), 0, 0.1)
    groups = [((0, 0, 100, 100), [strong]), ((80, 0, 180, 100), [weak])]
    result = stitch(groups, 180, 100, use_confidence=True)
    assert len(result) == 1
    assert result[0]["boxes"][0] == {"frame": 0, "box": [85 / 180, 0.2, 100 / 180, 0.4], "score": 0.9}


def test_sweep_crops_cover_frames_without_resizing():
    source = Image.new("RGB", (1920, 1080), (6, 10, 15))
    for grid in (2, 3, 4, 5):
        crop_regions = regions(*source.size, grid)
        assert len(crop_regions) == len(set(crop_regions)) == grid**2
        assert crop_regions[0][:2] == (0, 0)
        assert crop_regions[-1][2:] == source.size
        for i, (x, y, right, bottom) in enumerate(crop_regions):
            assert (right - x) % 16 == (bottom - y) % 16 == 0
            if i % grid:
                assert x < crop_regions[i - 1][2]
            if i >= grid:
                assert y < crop_regions[i - grid][3]
    frame = pad_for_stride(source)
    assert frame.size == (1920, 1088)
    assert frame.crop((0, 0, *source.size)).tobytes() == source.tobytes()


def test_sweep_reports_size_subbands_and_ap_from_real_scores():
    cid = "pilot.G336"
    small = local_box("person", [5, 5, 10, 13], (100, 100), 0, 0.1)
    medium = local_box("person", [5, 45, 15, 85], (100, 100), 0, 0.3)
    clips = [
        {
            "id": cid,
            "width": 100,
            "height": 100,
            "frames": [{}],
            "tracks": [{**small, "id": "A"}, {**medium, "id": "B"}],
        }
    ]
    records = [
        {
            "grid": 1,
            "frame": 0,
            "clip": cid,
            "region": (0, 0, 100, 100),
            "seconds": 1,
            "boxes": [small, medium],
            "calls": 1,
            "truncated": 0,
            "invalid": 0,
        }
    ]
    assert size_groups(10, cid, "person") == ["overall", "<40", "10–<20", "G336 small person"]
    assert size_groups(20, cid, "person") == ["overall", "<40", "20–<40", "G336 small person"]
    report = summarize(clips, {"person": "human"}, records, "yolo-native")
    assert report["1:0.01"]["recall"]["<10"] == [1, 1]
    assert report["1:0.25"]["recall"]["G336 small person"] == [0, 1]
    assert report["1:0.01"]["map_at_0_5"] == 1.0
    assert report["1:0.25"]["map_at_0_5"] == 0.5
    assert summarize(clips, {"person": "human"}, [{**records[0], "frame": 1}], "yolo-native") == {}
    duplicate_crops = [{**records[0], "grid": 2, "region": (0, 0, 64, 64)}] * 4
    assert summarize(clips, {"person": "human"}, duplicate_crops, "yolo-native") == {}


def test_sweep_qwen_retries_at_larger_cap_and_maps_padded_boxes(monkeypatch):
    caps = []

    def open_request(request, *, timeout):
        body = json.loads(request.data)
        caps.append(body["max_tokens"])
        assert body["repetition_penalty"] == 1.16
        encoded = body["messages"][0]["content"][1]["image_url"]["url"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as picture:
            assert picture.size == (64, 32)
        complete = len(caps) == 2
        choice = {
            "delta": {"content": '[{"label":"person","bbox_2d":[250,250,500,500]}]' if complete else "["},
            "finish_reason": "stop" if complete else "length",
        }
        return io.BytesIO(f"data: {json.dumps({'choices': [choice]})}\n\n".encode())

    monkeypatch.setattr("alive_labeler.raw_qwen.urlopen", open_request)
    boxes, stats = predict_qwen("https://mock.invalid/v1", "test", {"person": "human"}, Image.new("RGB", (40, 20)), 0)
    assert caps == [8192, 12288]
    assert boxes[0]["boxes"][0]["box"] == pytest.approx([0.4, 0.4, 0.8, 0.8])
    assert stats == {"calls": 2, "truncated": 0, "invalid": 0}


def test_gemma_sweep_uses_y_first_boxes_and_accounts_for_tokens(monkeypatch):
    def complete(url, key, model, content, **opts):
        assert model == "google/gemma-4-26b-a4b-it"
        assert "[ymin,xmin,ymax,xmax]" in content[0]["text"]
        assert opts["provider"] == {"only": ["Google"], "allow_fallbacks": False}
        return {
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
            "choices": [
                {"finish_reason": "stop", "message": {"content": '[{"label":"person","box_2d":[100,200,300,400]}]'}}
            ],
        }

    monkeypatch.setattr("alive_labeler.tile_sweep.completion", complete)
    boxes, stats = predict_gemma("https://mock.invalid/v1", "test", {"person": "human"}, Image.new("RGB", (40, 20)), 0)
    assert boxes[0]["boxes"][0]["box"] == [0.2, 0.1, 0.4, 0.3]
    assert stats == {"calls": 1, "truncated": 0, "invalid": 0, "estimated_usd": 0.00021}


@pytest.mark.parametrize(("mode", "size", "count"), [("frame", (1504, 832), 1), ("tile", (1104, 621), 4)])
def test_raw_qwen4b_full_frame_resize_and_native_tiles(tmp_path, mode, size, count):
    path = tmp_path / "frame.jpg"
    Image.new("RGB", (1920, 1080)).save(path)

    def complete(content):
        assert "bbox_2d" in content[0]["text"]
        encoded = content[1]["image_url"]["url"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            assert image.size == size
        return {
            "choices": [
                {"finish_reason": "stop", "message": {"content": '[{"label":"person","bbox_2d":[100,200,300,400]}]'}}
            ]
        }

    boxes, records = collect(path, 0, {"person": "human"}, "qwen4b", mode, complete)
    assert len(boxes) == len(records) == count
    if mode == "frame":
        assert boxes[0]["boxes"][0]["box"] == [0.1, 0.2, 0.3, 0.4]


@pytest.mark.parametrize(
    ("candidates", "expected"),
    [
        ([{"class": "person", "box": OTHER}], "No overlap"),
        ([{"class": "person", "box": [0.2, 0.1, 0.4, 0.3]}], "Loose or partial"),
        ([{"class": "bike", "box": BOX}], "Class mismatch"),
        ([{"class": "person", "box": [0.1, 0.1, 0.8, 0.8]}], "Duplicate or merged"),
        ([{"class": "person", "box": BOX}], "Duplicate or merged"),
    ],
)
def test_miss_diagnostics(candidates, expected):
    reason, _, nearest = categorize(BOX, "person", candidates, [{"box": BOX}, {"box": OTHER}])
    assert reason == expected
    assert nearest == candidates[0]


def test_gemini_native_coordinates_reorder_to_xyxy():
    rows = [{"label": "person", "box_2d": [100, 200, 350, 700]}, {"label": "person", "box_2d": [20, 3, 10, 90]}]
    tracks, invalid, missing = decode_boxes(json.dumps(rows), [3], {"person"}, box_format="gemini")
    assert (invalid, missing) == (1, [])
    assert tracks[0]["boxes"] == [{"frame": 3, "box": [0.2, 0.1, 0.7, 0.35]}]


def test_openrouter_budget_includes_byok_upstream_and_projects_remaining_cost():
    assert openrouter_cost({"cost": 0.01, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.2}}) == (
        pytest.approx(0.21)
    )
    assert openrouter_cost({"cost": 0.4, "cost_details": {"upstream_inference_cost": 0.3}}) == 0.4
    check_router_budget([0.21], 5, 2)
    with pytest.raises(RuntimeError, match="projects"):
        check_router_budget([0.21], 5, 1)
    with pytest.raises(RuntimeError, match="valid cost"):
        check_router_budget([openrouter_cost({"cost": 0, "is_byok": True})], 5, 1)


def test_native_grounding_keeps_frame_indices_and_rejects_invalid_rows():
    rows = [
        {"frame": 1, "detections": [{"label": "person", "bbox_2d": [100, 100, 300, 300]}]},
        {"frame": 0, "detections": [{"label": "person", "bbox_2d": [100, 100, 300, 1001]}]},
    ]
    tracks, invalid, missing = decode_boxes(json.dumps(rows), [0, 1, 2], {"person"})
    assert (invalid, missing) == (1, [2])
    assert tracks[0]["boxes"] == [{"frame": 1, "box": BOX}]
    clips = [{"id": "clip", "tracks": [{"class": "person", "boxes": [{"frame": n, "box": BOX} for n in (0, 1)]}]}]
    assert mean_best_iou(clips, {"clip": {"tracks": tracks}}) == 0.5


def test_native_grounding_sends_one_image_per_frame_call(tmp_path):
    images = []
    for n in range(2):
        image = tmp_path / f"{n}.jpg"
        image.write_bytes(bytes([n]))
        images.append(image)

    def complete(content, frame_count):
        assert frame_count == 1
        assert [part["type"] for part in content] == ["text", "image_url"]
        return {
            "choices": [{"message": {"content": '[{"label":"person","bbox_2d":[100,100,300,300]}]'}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10},
        }

    prediction, responses = predict_clip(images, {"person": "A human"}, "frame", complete)
    assert [track["boxes"][0]["frame"] for track in prediction["tracks"]] == [0, 1]
    assert [row["frames"] for row in responses] == [[0], [1]]
    assert (prediction["input_tokens"], prediction["output_tokens"], prediction["tool_calls"]) == (200, 20, {})


def test_native_grounding_requests_8192_output_tokens(monkeypatch):
    def open_request(request, *, timeout):
        body = json.loads(request.data)
        assert body["max_tokens"] == 8192
        assert body["stream"] and body["stream_options"]["include_usage"]
        return io.BytesIO(
            b'data: {"choices":[{"delta":{"content":"["},"finish_reason":null}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"]"},"finish_reason":"stop"}]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":2}}\n\n'
            b"data: [DONE]\n\n"
        )

    monkeypatch.setattr("alive_labeler.raw_qwen.urlopen", open_request)
    assert completion("https://mock.invalid/v1", "test", "mock", []) == {
        "choices": [{"message": {"content": "[]"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 2},
    }


def test_glm_benchmark_pins_baseten_and_marks_comparison_only(monkeypatch, tmp_path):
    Image.new("RGB", (200, 100)).save(tmp_path / "frame.jpg")
    manifest = tmp_path / "clips.json"
    manifest.write_text(
        json.dumps(
            {
                "clips": [{"id": "clip", "height": 100, "tracks": [], "frames": [{"file": "frame.jpg"}]}],
                "classes": {"person": "human"},
            }
        )
    )

    def open_request(request, *, timeout):
        body = json.loads(request.data)
        assert body["model"] == "z-ai/glm-5.4"
        assert body["provider"]["only"] == ["baseten"]
        assert body["provider"]["allow_fallbacks"] is False
        assert "enforce_distillable_text" not in body["provider"]
        assert body["reasoning"] == {"effort": "low"}
        return io.BytesIO(
            b'data: {"choices":[{"delta":{"content":"[]"},"finish_reason":"stop"}]}\n\n'
            b'data: {"choices":[],"usage":{"cost":0.01}}\n\n'
            b"data: [DONE]\n\n"
        )

    monkeypatch.setenv("INTEL_OPENROUTER_API_KEY", "test")
    monkeypatch.setattr("alive_labeler.raw_qwen.urlopen", open_request)
    output = tmp_path / "results"
    run_raw_benchmark(manifest, output, "glm", "frame", 1)
    metadata = json.loads((output / "trace-metadata.json").read_text())
    assert metadata["purpose"] == "comparison_only"
    assert metadata["comparison_only"] and not metadata["training_eligible"]
    assert json.loads((output / "metrics.json").read_text())["per_clip"]["clip"]["cost"] == 0.01


def test_pilot_accounts_for_model_and_detector_usage_and_router_cost():
    messages = [
        {"role": "toolResult", "toolName": "detect"},
        {
            "role": "assistant",
            "usage": {
                "input": 100,
                "output": 30,
                "cacheRead": 10,
                "cacheWrite": 0,
                "totalTokens": 140,
                "cost": {"total": 0.001, "totalFromProvider": True},
            },
        },
    ]
    assert review_usage(messages, [Detection([], 50, 7)]) == {
        "tool_calls": {"detect": 1},
        "input_tokens": 160,
        "output_tokens": 37,
        "router_cost_usd": 0.001,
    }
    assert review_usage(messages, [Detection([], 50)])["output_tokens"] is None
    assert no_teacher_route([{"role": "assistant", "errorMessage": "Strict teacher route unavailable"}])
    assert not no_teacher_route([{"role": "assistant", "errorMessage": "Model request failed"}])


def track(identifier, *frames, label="person", box=BOX, confidence=1.0):
    return {
        "id": identifier,
        "class": label,
        "boxes": [{"frame": frame, "box": box, "score": confidence} for frame in frames],
    }


def test_activity_anchor_centers_earliest_supported_event(tmp_path):
    path = tmp_path / "activities.yml"
    path.write_text(
        "- {act: {act2: {person_rides_bicycle: 1}, timespan: [{tsr0: [90, 110]}]}}\n"
        "- {act: {act2: {person_rides_bicycle: 1}, timespan: [{tsr0: [50, 58]}]}}\n"
        "- {act: {act2: {unsupported: 1}, timespan: [{tsr0: [1, 4]}]}}\n"
    )
    assert activity_anchor(path, stride=15, count=4) == 31


def test_kpf_keeps_track_ids_clips_boxes_and_remaps_frames(tmp_path):
    types = tmp_path / "types.yml"
    geom = tmp_path / "geom.yml"
    types.write_text(
        "- {types: {id1: 9223372036854775807, cset3: {bicycle: 1.0}}}\n"
        "- {types: {id1: 2, cset3: {person: 1.0}}}\n"
        "- {types: {id1: 3, cset3: {other: 1.0}}}\n"
    )
    geom.write_text(
        "- {geom: {id1: 9223372036854775807, ts0: 14, g0: -5 10 110 40}}\n"
        "- {geom: {id1: 9223372036854775807, ts0: 10, g0: 10 10 30 40}}\n"
        "- {geom: {id1: 2, ts0: 11, g0: 10 10 30 40}}\n"
        "- {geom: {id1: 3, ts0: 10, g0: 10 10 30 40}}\n"
    )
    assert load_tracks(types, geom, range(10, 15, 2), 100, 50) == [
        {
            "id": "9223372036854775807",
            "class": "bike",
            "boxes": [
                {"frame": 0, "box": [0.1, 0.2, 0.3, 0.8]},
                {"frame": 2, "box": [0.0, 0.2, 1.0, 0.8]},
            ],
        }
    ]


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="MEVA needs FFmpeg")
def test_keyframes_use_exact_decoded_indices(tmp_path):
    video = tmp_path / "video.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=2",
            "-frames:v",
            "6",
            "-c:v",
            "ffv1",
            video,
        ],
        check=True,
    )
    assert video_dimensions(video) == (64, 48)
    full = extract_keyframes(video, tmp_path / "full", 0, 1, 6)
    selection = extract_keyframes(video, tmp_path / "selected", 1, 2, 3)
    assert [p.read_bytes() for p in selection] == [full[i].read_bytes() for i in (1, 3, 5)]
    assert full[0].read_bytes() != selection[0].read_bytes()


def test_metrics_include_duplicate_and_absent_class_false_positives():
    truth = {"a": [track("gt", 0, 1)], "b": [track("gt", 0)]}
    predictions = {
        "a": [track("p", 0), track("q", 1, confidence=0.8), track("duplicate", 0, confidence=0.9)],
        "b": [track("p", 0, confidence=0.7), track("vehicle", 0, label="vehicle", confidence=0.95)],
    }
    result = score(truth, predictions, ["person", "vehicle"], 2 / 3)
    assert result["map_at_0_5"] == pytest.approx(5 / 6)
    assert result["ap_at_0_5_by_class"]["vehicle"] is None
    assert result["precision"] == pytest.approx(3 / 5)
    assert result["precision_at_matched_recall"] == pytest.approx(3 / 5)
    assert result["recall"] == 1
    assert result["idf1"] == pytest.approx(4 / 8)
    assert score(truth, {"a": [track("wrong", 0, box=OTHER)]}, ["person"], 0.5)["precision_at_matched_recall"] is None


def test_coco_export_preserves_images_and_scales_falcon_prelabels(tmp_path):
    image_path = tmp_path / "frame.png"
    Image.new("RGB", (20, 40)).save(image_path)
    event = {"type": "person_rides_bicycle", "actor_track_ids": ["actor"], "evidence_frames": [0]}
    actor = track("actor", 0)
    manifest = tmp_path / "clips.json"
    manifest.write_text(
        json.dumps(
            {
                "classes": {"person": "human"},
                "clips": [
                    {
                        "id": "clip",
                        "frames": [{"file": "frame.png", "time_s": 1.0, "source_frame": 30}],
                        "events": [event],
                        "tracks": [actor],
                    }
                ],
            }
        )
    )
    clip = tmp_path / "clip"
    clip.mkdir()
    (clip / "detections.json").write_text(
        json.dumps([{"frame": 0, "prompt": "person", "boxes": [{"box": [0.25, 0.25, 0.75, 0.75]}]}])
    )
    output = tmp_path / "export.zip"
    assert export_coco(manifest, tmp_path, output) == (1, 1)
    with ZipFile(output) as archive:
        assert archive.read("clip-000.png") == image_path.read_bytes()
        assert b"CC BY 4.0" in archive.read("ATTRIBUTION.txt")
        labels = json.loads(archive.read("_annotations.coco.json"))
        analysis = json.loads(archive.read("clip-analysis.json"))["clips"][0]
    assert labels["images"][0]["file_name"] == "clip-000.png"
    assert labels["annotations"][0]["bbox"] == [5, 10, 10, 20]
    assert analysis["scene_analysis"] is None
    assert analysis["frames"] == [{"coco_image_id": 1, "time_s": 1.0, "source_frame": 30}]
    assert analysis["events"] == [event]
    assert analysis["meva_actor_tracks"] == [actor]

    scene = {"title": "Rider on path", "level": 1}
    teacher = tmp_path / "teacher"
    strict = teacher / "clip" / "strict"
    snapshots = strict / "snapshots"
    snapshots.mkdir(parents=True)
    (strict / "session.jsonl").write_text('{"type":"session"}\n{"type":"message","id":"abc"}\n')
    (snapshots / "abc.json").write_text(json.dumps({"scene_analysis": scene}))
    draft_output = tmp_path / "teacher-draft.zip"
    assert export_coco(manifest, tmp_path, draft_output, teacher=teacher) == (1, 1)
    with ZipFile(draft_output) as archive:
        analysis = json.loads(archive.read("clip-analysis.json"))["clips"][0]
    assert analysis["scene_analysis_source"] == "teacher_draft"
    assert analysis["scene_analysis"] == scene

    (strict.parent / "labels.json").write_text(json.dumps({"scene_analysis": {**scene, "level": 2}}))
    submitted_output = tmp_path / "teacher-submission.zip"
    assert export_coco(manifest, tmp_path, submitted_output, teacher=teacher) == (1, 1)
    with ZipFile(submitted_output) as archive:
        analysis = json.loads(archive.read("clip-analysis.json"))["clips"][0]
    assert analysis["scene_analysis_source"] == "teacher_submission"
    assert analysis["scene_analysis"]["level"] == 2


def test_stationary_ignore_preserves_matches_and_recall():
    object_box = [0.0, 0.0, 0.25, 0.25]
    boxes = [{"frame": i, "box": object_box} for i in range(3)]
    assert track_motion(boxes) == "stationary"
    assert track_motion(boxes[:1]) == "moving"
    assert track_motion([boxes[0], {**boxes[1], "box": [0.5, 0, 0.75, 0.25]}, boxes[-1]]) == "moving"
    reference = {"clip": [{"class": "person", "id": "one", "boxes": boxes[:2]}]}
    predicted = {"clip": [{"class": "person", "id": "two", "boxes": boxes}]}
    strict = score(reference, predicted, ["person"], 0.5)
    ignored = score(reference, predicted, ["person"], 0.5, ignore_stationary=True)
    assert strict["map_at_0_5"] == 2 / 3
    assert ignored["map_at_0_5"] == 1
    assert ignored["recall"] == strict["recall"] == 1
    assert ignored["idf1"] == strict["idf1"]


def test_equal_confidences_form_one_recall_operating_point():
    truth = {"a": [track("gt", 0)]}
    predictions = {"a": [track("tp", 0), track("fp", 0, box=OTHER)]}
    result = score(truth, predictions, ["person"], 1.0)
    assert result["map_at_0_5"] == result["precision_at_matched_recall"] == 0.5


def test_actor_check_requires_correct_grounded_ids():
    truth = {"a": [{**track("gt", 0), "class": "person"}]}
    predictions = {"a": [track("T1", 0), track("T2", 0, box=OTHER)]}
    weights = track_weights(truth, predictions)
    activity = [{"type": "person_rides_bicycle", "actor_track_ids": ["gt"], "evidence_frames": [0]}]
    event = {"type": "person_rides_bicycle", "start": 0, "end": 0}
    right = activity_answer(json.dumps([{**event, "actor_track_ids": ["T1"]}]), predictions["a"], 1)
    wrong = activity_answer(json.dumps([{**event, "actor_track_ids": ["T2"]}]), predictions["a"], 1)
    assert score_events({"a": activity}, {"a": wrong})["f1"] == 1
    assert actor_events({"a": activity}, {"a": wrong}, weights)["f1"] == 0
    assert actor_events({"a": activity}, {"a": right}, weights)["f1"] == 1
    with pytest.raises(ValueError, match="actor ID"):
        activity_answer(json.dumps([{**event, "actor_track_ids": ["unknown"]}]), predictions["a"], 1)


def test_track_activity_uses_two_images_and_scores_fixes(tmp_path):
    frame = tmp_path / "frame.jpg"
    Image.new("RGB", (64, 48), "navy").save(frame)
    tracks = [track("T1", 0, box=[0.08, 0.08, 0.32, 0.32]), track("T2", 0, box=OTHER)]
    clip = {"id": "a", "height": 48, "tracks": [track("gt", 0)]}
    event = {"type": "person_rides_bicycle", "actor_track_ids": ["T1"], "start": 0, "end": 0}
    replies = iter([{"decision": "fix_box", "frame": 0, "box": [100, 100, 300, 300]}, {"decision": "reject"}, [event]])
    calls = []

    def send(content):
        calls.append(content)
        assert [part["type"] for part in content] == ["text", "image_url", "image_url"]
        return {"choices": [{"message": {"content": json.dumps(next(replies))}, "finish_reason": "stop"}]}

    result = run_clip(
        send, tmp_path, tmp_path / "result", [frame], clip, tracks, {"T1": [frame, frame], "T2": [frame, frame]}
    )
    assert len(calls) == 3
    assert result["rejects"] == {"unmatched": 1}
    assert result["fixes"][0]["outcome"] == "improved"
    assert result["activity"]["answer"] == [{**event, "evidence_frames": [0]}]
    assert result["kept"][0]["boxes"][0]["box"] == BOX
    assert box_metrics([clip], {"a": result["kept"]})["<40"]["precision"] == 1
    with pytest.raises(ValueError, match="track decision"):
        review_answer('{"decision":"fix_box","frame":1,"box":[100,100,300,300]}', tracks[0])


def test_sft_trial_corrects_a_missed_box_and_preserves_unverified_tracks():
    truth = track("gt", 0, 1)
    mixed = track("T1", 0)
    mixed["boxes"].append(track("T1", 1, box=[0.22, 0.1, 0.42, 0.3])["boxes"][0])
    unmatched = track("T2", 0, box=OTHER)
    tracks = [mixed, unmatched]
    clip = {"id": "clip", "tracks": [truth], "height": 100}
    outcomes, mapping = track_targets(clip, tracks)
    assert mapping == {"T1": "gt"}
    assert outcomes == {
        "T1": ("fix_box", {"decision": "fix_box", "frame": 1, "box": [100, 100, 300, 300]}),
        "T2": ("verify_empty", None),
    }
    assert box_metrics([clip], {"clip": tracks})["overall"]["recall"] == 0.5
    fixed = apply_targets(tracks, outcomes)
    assert box_metrics([clip], {"clip": fixed})["overall"]["recall"] == 1
    assert fixed[0]["boxes"][1]["box"] == BOX
    assert fixed[1] == unmatched
    assert empty_answer(" No\n")
    assert not empty_answer("yes")
    with pytest.raises(ValueError, match="yes or no"):
        empty_answer("not sure")


def test_preserving_bytetrack_inputs_keeps_duplicate_and_low_score_boxes():
    raw = [
        track("a", 0, confidence=0.99),
        track("b", 1, confidence=0.99),
        track("c", 0, box=OTHER, confidence=0.01),
        track("d", 0, box=OTHER, confidence=0.01),
        track("e", 2, box=OTHER, confidence=0.01),
    ]
    grouped = tracked(raw, 3, preserve_unmatched=True)
    original = [prediction["boxes"][0] for prediction in raw]
    assert sorted(row["score"] for prediction in grouped for row in prediction["boxes"]) == [0.01] * 3 + [0.99] * 2
    assert sorted(json.dumps(row) for prediction in grouped for row in prediction["boxes"]) == sorted(
        json.dumps(row) for row in original
    )
    assert [prediction["boxes"] for prediction in grouped if len(prediction["boxes"]) == 2] == [original[:2]]
    volume = review_volume({"clip": {"tracks": grouped, "raw": raw}})["clip"]
    assert volume["one_track_calls"] == 4
    assert volume["batched_calls"]["16"] == 3


def test_sft_trial_keep_threshold_and_fragmented_gt_ids():
    truth = track("gt", 0, 1, 2, 4)
    mostly_good = track("T1", 0, 1, 2, 3, box=[0.15, 0.1, 0.35, 0.3])
    fragment = track("T2", 4)
    outcomes, actors = track_targets({"id": "clip", "tracks": [truth]}, [mostly_good, fragment])
    assert outcomes == {tid: ("keep", {"decision": "keep"}) for tid in ("T1", "T2")}
    assert actors == {"T1": "gt"}
    assert empty_indices("[1, 3]", 3) == [1, 3]
    for invalid in ("[1, 1]", "[true]", "[4]", "null"):
        with pytest.raises(ValueError, match="distinct crop numbers"):
            empty_indices(invalid, 3)


def test_sft_trial_groups_missing_boxes_and_gates_empty_tiles(tmp_path):
    truth = [
        track("covered", 0, box=[0.04, 0.04, 0.10, 0.10]),
        track("missing1", 0, box=[0.13, 0.08, 0.15, 0.12]),
        track("missing2", 0, box=[0.18, 0.08, 0.20, 0.12]),
        track("needs_fix", 0, box=[0.4, 0.4, 0.5, 0.5]),
    ]
    clip = {"id": "clip", "width": 640, "height": 640, "frames": [{}], "tracks": truth}
    raw = [
        track("match", 0, box=[0.04, 0.04, 0.10, 0.10], confidence=0.3),
        track("loose", 0, box=[0.45, 0.4, 0.55, 0.5], confidence=0.3),
        track("possible_real", 0, box=[0.9, 0.90, 0.95, 0.95], confidence=0.04),
    ]
    fixes, missing = observation_targets(clip, tracked(raw[:2], 1, preserve_unmatched=True))
    assert len(fixes) == 1
    adds, empties, counts = add_candidates(clip, raw, 0.3, missing)
    assert len(adds) == 1
    assert len(adds[0]["target"]) == counts["missed_boxes"] == 2
    empty_tiles = {row["tile"]: row for row in empties}
    assert empty_tiles.keys().isdisjoint({adds[0]["tile"], 5})
    assert not empty_tiles[15]["proposals"]
    for predicted, actual in zip(added_tracks(adds), truth[1:3], strict=True):
        assert predicted["boxes"][0]["box"] == pytest.approx(actual["boxes"][0]["box"], abs=0.001)
    frame = tmp_path / "frame.jpg"
    Image.new("RGB", (640, 640)).save(frame)
    row = add_inputs([frame], tmp_path, adds[0])
    assert row["target"] == adds[0]["target"]
    with Image.open(row["paths"][0]) as image:
        assert image.size == (640, 640)


def test_sft_trial_fixes_available_boxes_without_stealing_matches():
    truth = [
        track("covered", 0, box=[0.1, 0.1, 0.3, 0.3]),
        track("close", 0, box=[0.2, 0.1, 0.4, 0.3]),
        track("to_fix", 1, 2, box=[0.1, 0.1, 0.3, 0.3]),
        track("to_add", 3, box=[0.1, 0.1, 0.3, 0.3]),
    ]
    draft = [
        track("valid", 0, box=[0.1, 0.1, 0.3, 0.3]),
        track("loose", 1, 2, box=[0.18, 0.1, 0.38, 0.3]),
        track("bad", 3, box=[0.22, 0.1, 0.42, 0.3]),
    ]
    fixes, missing = observation_targets({"id": "clip", "tracks": truth}, draft)
    assert fixes == {
        "loose": {frame: {"decision": "fix_box", "frame": frame, "box": [100, 100, 300, 300]} for frame in (1, 2)}
    }
    assert missing == {0: [("person", [0.2, 0.1, 0.4, 0.3])], 3: [("person", BOX)]}
    outcomes = {row["id"]: ("unclear", None) for row in draft}
    revised = apply_targets(draft, outcomes, fixes)
    assert revised[0] == draft[0] and revised[2] == draft[2]
    assert [row["box"] for row in revised[1]["boxes"]] == [BOX, BOX]


def test_sft_trial_sweep_keeps_floor_and_minimizes_calls(tmp_path):
    truth = track("gt", 0, 1, 2, 3, 4)
    clip = {"id": "clip", "frames": [{"file": "frame.jpg"}] * 5, "height": 100, "tracks": [truth], "events": []}
    raw = [track(str(i), i, confidence=score) for i, score in enumerate((0.01, 0.1, 0.1, 0.1, 0.1))]
    raw += [track(f"background{i}", 0, box=OTHER, confidence=0.05) for i in range(16)]
    cache = tmp_path / "clip"
    cache.mkdir()
    (cache / "detector-review.json").write_text(json.dumps({"plain_0.01": raw}))
    threshold, sweep, _ = threshold_sweep([clip], tmp_path, tmp_path, tmp_path / "sweep")
    assert threshold == 0.1
    assert sweep[0.01]["draft"]["overall"]["recall"] == 1
    assert sweep[0.1]["oracle_fixes"]["overall"]["recall"] == 0.8
    assert sweep[0.1]["volume"]["clip"]["one_track_calls"] == 4


def test_sft_trial_preserves_activity_gaps_and_exports_inline_images(tmp_path):
    event = {"type": "person_rides_bicycle", "actor_track_ids": ["gt"], "evidence_frames": [0, 1, 3]}
    ungrounded = {**event, "actor_track_ids": ["gt", "missing"]}
    targets, dropped = activity_targets([event, ungrounded], {"T1": "gt"})
    assert dropped == 1
    assert targets == [
        {"type": event["type"], "actor_track_ids": ["T1"], "start": 0, "end": 1},
        {"type": event["type"], "actor_track_ids": ["T1"], "start": 3, "end": 3},
    ]
    paths = [tmp_path / name for name in ("frame.jpg", "sheet.jpg")]
    for path, color in zip(paths, ("navy", "red"), strict=True):
        Image.new("RGB", (64, 48), color).save(path)
    row = halo_row("Label the activity", paths, targets)
    assert json.loads(row["tools"]) == []
    user, assistant = json.loads(row["conversation"])
    assert [user["role"], assistant["role"]] == ["user", "assistant"]
    assert json.loads(assistant["content"]) == targets
    parts = user["content"]
    assert [part["type"] for part in parts] == ["text", "image", "image"]
    assert [base64.b64decode(part["image"].split(",", 1)[1]) for part in parts[1:]] == [
        path.read_bytes() for path in paths
    ]


def test_sft_dataset_uses_camera_splits_and_excludes_hand_labels(tmp_path):
    def source(i, camera):
        return f"2018-03-05.13-{i:02d}-00.13-59-00.school.{camera}"

    hand = [source(i, "G100") for i in range(20)]
    train, val, test = source(20, "G100"), source(21, "G101"), source(22, "G102")
    index = tmp_path / "index"
    index.write_text("\n".join(["23 meva clips", "23 eo", val, *hand, test, train]))
    labels = tmp_path / "hand.md"
    labels.write_text("\n".join(f"`{cid}`" for cid in hand))
    manifest = tmp_path / "split.json"
    manifest.write_text(
        json.dumps(
            {
                "annotation_revision": ANNOTATION_REVISION,
                "hand_label_clip_list": labels.name,
                "splits": {"train": ["G100"], "validation": ["G101"], "test": ["G102"]},
            }
        )
    )
    assert dataset_sources(index, manifest) == {"train": [train], "validation": [val]}


def test_modal_detection_preserves_raw_proposals_and_skips_existing_checkpoint(tmp_path):
    pytest.importorskip("modal")
    from alive_labeler.sft_modal import compare_checkpoint, save_detection  # noqa: PLC0415

    (tmp_path / "detections").mkdir()
    clip = {"id": "clip", "frames": [{"file": "remote.jpg"}]}
    proposals = [
        {"class": "person", "boxes": [{"frame": 0, "box": [0.1, 0.2, 0.3, 0.4], "score": score}]}
        for score in (0.6, 0.09)
    ]
    assert save_detection(tmp_path, "clip", clip, proposals, [b"frame"])
    assert not save_detection(tmp_path, "clip", clip, [], [b"replacement"])
    checkpoint = json.loads((tmp_path / "detections" / "clip.json").read_text())
    assert checkpoint["raw"] == proposals
    assert (tmp_path / "modal-frames" / "clip" / "000.jpg").read_bytes() == b"frame"
    assert compare_checkpoint(checkpoint, clip, proposals)["min_iou"] == 1
    with pytest.raises(ValueError, match="counts"):
        compare_checkpoint(checkpoint, clip, proposals[1:])


def test_modal_detection_reserves_attempts_across_runs(tmp_path):
    pytest.importorskip("modal")
    from alive_labeler.sft_modal import reserve_attempts  # noqa: PLC0415

    ledger = tmp_path / "budget.json"
    assert reserve_attempts(ledger, 2) == 0.048
    with pytest.raises(ValueError, match=r"exceed \$15"):
        reserve_attempts(ledger, 625)
    assert reserve_attempts(ledger, 2) == 0.096


def test_sft_dataset_caps_teacher_verified_reviews_but_not_box_fixes(monkeypatch, tmp_path):
    frame = tmp_path / "input.jpg"
    Image.new("RGB", (128, 128)).save(frame)
    counts = {"keep": 21, "fix_box": 22, "verify_empty": 16 * 11}
    context = {
        "clip": {"height": 128, "events": [], "tracks": []},
        "frames": [frame],
        "directory": tmp_path,
        "activities": [],
        "tracks": [],
        "mapping": {},
        "candidates": [],
        "outcomes": {},
        "fixes": {},
    }
    monkeypatch.setattr("alive_labeler.sft_dataset.proposal_inputs", lambda *a: ("review", [frame]))
    for decision, count in counts.items():
        for i in range(count):
            tid = f"{decision}:{i}"
            track = {"id": tid, "boxes": [{"frame": 0, "box": BOX}]}
            context["candidates"].append({"clip": "clip", "band": "<40", "track": track})
            context["outcomes"][tid] = (decision, None)
            if decision == "fix_box":
                context["fixes"][tid] = {0: {"frame": 0, "box": [100, 100, 300, 300]}}

    class Teacher:
        answers = iter((False, None, *([True] * 20), False, True, True))

        def record(self, paths, prompt, parse, max_tokens):
            assert len(paths) == 2
            return {"answer": next(self.answers)}

    empties = [{"tile": tile} for tile in range(4)]
    monkeypatch.setattr(
        "alive_labeler.sft_dataset.search_inputs",
        lambda _frames, _directory, row: (str(row["tile"]), [frame, frame]),
    )
    rows = list(clip_rows(context, [], empties, Teacher()))
    assert [row[0] for row in rows].count("keep") == 20
    assert [row[0] for row in rows].count("fix_box") == 22
    assert [row[0] for row in rows].count("remove") == 20
    assert not any(row[0] == "review16" for row in rows)
    assert len(list((tmp_path / "remove-check").iterdir())) == 22
    assert [row[2] for row in rows if row[0] == "empty_add"] == ["1", "2"]


def test_sft_dataset_retries_transient_verification_errors_and_reuses_success(monkeypatch, tmp_path):
    monkeypatch.setenv("INTEL_OPENROUTER_API_KEY", "test")
    frame = tmp_path / "input.jpg"
    frame.write_bytes(b"test")
    delays = []
    monkeypatch.setattr("alive_labeler.sft_dataset.sleep", delays.append)
    errors = iter([TimeoutError("timed out"), HTTPError("https://example.test", 429, "rate limited", {}, None)])
    calls = []

    def complete(*args, **kwargs):
        calls.append((args[2], kwargs["provider"], kwargs["reasoning"]))
        if error := next(errors, None):
            raise error
        return {
            "choices": [{"message": {"content": "[1]"}, "finish_reason": "stop"}],
            "usage": {"cost": 0.01},
        }

    monkeypatch.setattr("alive_labeler.sft_trial.completion", complete)
    model = "google/gemini-4-neon"
    verify = DatasetVerifier(1, tmp_path, model=model)
    assert verify.batch((frame, [{}]))[1] == [1]
    assert delays == [1, 2]
    assert calls == [(model, {"require_parameters": True}, {"effort": "minimal"})] * 3
    assert DatasetVerifier(1, tmp_path, model=model).batch((frame, [{}]))[1] == [1]
    assert len(calls) == 3
    strict = DatasetVerifier(1, tmp_path)
    assert strict.spent == 0.01
    assert strict.batch((frame, [{}]))[1] == [1]
    assert calls[-1][0] == "qwen/qwen3.8-27b"
    assert calls[-1][1]["enforce_distillable_text"]


def test_context_remove_rechecks_largest_box_per_temporal_segment(monkeypatch, tmp_path):
    monkeypatch.setenv("INTEL_OPENROUTER_API_KEY", "test")
    frame = tmp_path / "frame.jpg"
    Image.new("RGB", (640, 360)).save(frame)
    boxes = [{"frame": i, "box": [0, 0.2, width, 0.3]} for i, width in enumerate([0.03, 0.05, 0.06, 0.03, 0.03, 0.04])]
    track = {"id": "T1", "boxes": boxes}
    verify = DatasetVerifier(1, tmp_path)
    answers = iter(["no", "yes", "no", "unknown", "no", "no", "no", "no", "no"])

    def complete(content, **kwargs):
        prompt, full, crop = content
        assert "ANY part" in prompt["text"]
        assert "If unsure, answer yes" in prompt["text"]
        for image, expected_long_side in ((full, 640), (crop, 448)):
            jpeg = base64.b64decode(image["image_url"]["url"].split(",", 1)[1])
            with Image.open(io.BytesIO(jpeg)) as decoded:
                assert max(decoded.size) == expected_long_side
        return {
            "choices": [{"message": {"content": next(answers)}, "finish_reason": "stop"}],
            "usage": {"cost": 0.001},
        }

    verify.complete = complete
    for name, expected in (("visible", "yes"), ("uncertain", "unclear"), ("empty", "no")):
        verdict, records = verify_remove_context(verify, [frame] * len(boxes), track, tmp_path / name)
        assert verdict == expected
        assert [record["images"][0] for record in records] == [f"{name}/{i}-full.jpg" for i in (1, 2, 5)]


def test_handlabel_selection_uses_distinct_dates_and_held_out_cameras():
    splits = {
        "train": ["G299"],
        "validation": ["G340", "G421", "G479", "G638"],
        "test": ["G301", "G326", "G330", "G331", "G424", "G506"],
    }
    clips = [
        f"2018-03-{day:02d}.14-00-00.14-05-00.school.{camera}"
        for split in splits.values()
        for camera in split
        for day in range(5, 10)
    ]
    held_out = {clip for clip in clips if clip.startswith("2018-03-05") and clip.endswith("G326")}
    plan = select_clips(clips, splits, held_out)
    assert plan == select_clips(reversed(clips), splits, held_out)
    assert set(plan) >= held_out
    assert len(plan) == 30
    counts = Counter()
    for clip, (split, keys) in plan.items():
        camera = clip.rsplit(".", 1)[1]
        assert camera in splits[split]
        assert len(keys) in (4, 8)
        assert keys[0] == 0 and keys[-1] == 7 and keys == sorted(set(keys))
        counts[camera] += len(keys)
    assert counts == dict.fromkeys(splits["validation"] + splits["test"], 20)
    assert len({clip.split(".", 1)[0] for clip in plan if clip.endswith("G479")}) == 3
    one_day_camera = [clip for clip in clips if not clip.endswith("G479")] + [
        f"2018-03-05.{hour:02d}-00-00.{hour:02d}-05-00.hospital.G479" for hour in (10, 12, 14)
    ]
    assert (
        sum(
            len(keys)
            for clip, (_, keys) in select_clips(one_day_camera, splits, held_out).items()
            if clip.endswith("G479")
        )
        == 20
    )


def test_remove_second_opinion_uses_separate_conservative_checks(tmp_path):
    frame = tmp_path / "frame.jpg"
    Image.new("RGB", (160, 90)).save(frame)
    track = {"id": "T1", "boxes": [{"frame": index, "box": [0, 0, 0.2, 0.2]} for index in range(2)]}

    class Verify:
        def record(self, images, prompt, parse, max_tokens):
            assert images[0].exists() and images[1].exists()
            assert "If unsure, answer yes" in prompt
            if prompt == VEHICLE and images[0].name == "1-full.jpg":
                return {"answer": parse("yes")}
            if prompt == PERSON:
                return {}
            return {"answer": parse("no")}

    checks = {"original": "no", "sample-1": "no", "sample-2": "no"}
    for name, prompt in (("vehicle", VEHICLE), ("person", PERSON)):
        checks[name], _ = verify_remove_context(Verify(), [frame, frame], track, tmp_path / name, prompt=prompt)
    assert checks["vehicle"] == "yes"
    assert checks["person"] == "unclear"
    assert decisions(checks) == {
        "original": True,
        "vehicle": False,
        "vehicle_and_person": False,
        "sampled_twice": True,
    }
    assert not decisions({**checks, "sample-2": "unclear"})["sampled_twice"]


def test_sft_dataset_exhausted_checks_are_unclear_but_auth_and_budget_fail(monkeypatch, tmp_path):
    monkeypatch.setenv("INTEL_OPENROUTER_API_KEY", "test")
    frame, tile, sheet = (tmp_path / f"{name}.jpg" for name in ("frame", "tile", "sheet"))
    for path in (frame, tile, sheet):
        path.write_bytes(b"test")
    delays = []
    monkeypatch.setattr("alive_labeler.sft_dataset.sleep", delays.append)
    verify = DatasetVerifier(1, tmp_path)

    def timeout(*args, **kwargs):
        raise TimeoutError("The read operation timed out")

    verify.complete = timeout
    assert not verify(frame)
    assert not verify.covered((tile, frame))
    assert verify.batch((sheet, [{}]))[1] is None
    assert delays == [1, 2, 4] * 3
    records = [json.loads(line) for line in verify.ledger.read_text().splitlines()]
    assert len(records) == 3
    assert all("timed out" in r["error"] and "answer" not in r for r in records)

    def unauthorized(*args, **kwargs):
        raise HTTPError("https://example.test", 401, "unauthorized", {}, None)

    resumed = DatasetVerifier(1, tmp_path)
    resumed.complete = unauthorized
    with pytest.raises(RuntimeError, match="HTTP Error 401"):
        resumed(frame)
    resumed.spent = 1
    with pytest.raises(RuntimeError, match="budget reached"):
        resumed(frame)
    assert delays == [1, 2, 4] * 3


def test_sft_dataset_exports_row_provenance_and_refuses_mixed_model_shards(monkeypatch, tmp_path):
    monkeypatch.setenv("INTEL_OPENROUTER_API_KEY", "test")
    sources = {"train": ["first", "second"], "validation": ["third"]}
    inputs = tmp_path / "detections"
    inputs.mkdir()
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"image")
    for cid in ("first", "second", "third"):
        (inputs / f"{cid}.json").write_text(json.dumps({"clip": {}, "raw": [], "frames": [str(frame)]}))

    def prepare(clip, frames, raw, directory, **kwargs):
        directory.mkdir(parents=True)
        return {"clip": {"events": []}, "mapping": {}, "tracks": [], "directory": directory}, ([], [], None)

    def render(context, *args):
        image = context["directory"] / "activity.jpg"
        image.write_bytes(frame.read_bytes())
        yield "activity", "n/a", "prompt", [image, image], []

    monkeypatch.setattr("alive_labeler.sft_dataset.prepare_review", prepare)
    monkeypatch.setattr("alive_labeler.sft_dataset.clip_rows", render)
    model = "google/gemini-4-neon"
    configure_export(tmp_path, sources, 0.30)
    configure_export(tmp_path, sources, 0.30)
    with pytest.raises(ValueError, match="cutoff differs"):
        configure_export(tmp_path, sources, 0.10)
    settings = tmp_path / "export-config.json"
    assert json.loads(settings.read_text())["row_format"] == ROW_FORMAT
    settings.write_text(json.dumps({"threshold": 0.30}))
    with pytest.raises(ValueError, match="row format differs"):
        configure_export(tmp_path, sources, 0.30)
    settings.write_text(json.dumps({"threshold": 0.30, "row_format": ROW_FORMAT}))
    export_pending(tmp_path, sources, DatasetVerifier(1, tmp_path, model=model), workers=2, discard_review_images=True)
    row = json.loads((tmp_path / "train" / "second.jsonl").read_text())
    assert row["metadata"] == {"verifier_model": model, "clip": "second", "type": "activity", "size_band": "n/a"}
    assert list((tmp_path / "review").iterdir()) == []
    assert json.loads(row["conversation"])[0]["content"][1]["image"] == "data:image/jpeg;base64,aW1hZ2U="
    assert export_splits(tmp_path, sources)["train"]["rows"] == {"activity": 2}
    with pytest.raises(ValueError, match="move old shards aside"):
        export_pending(tmp_path, sources, DatasetVerifier(1, tmp_path), workers=2)


def test_full_frame_search_keeps_and_deduplicates_complete_targets(tmp_path):
    frame = tmp_path / "source.jpg"
    Image.new("RGB", (800, 400)).save(frame)
    object_box = [0.19, 0.2, 0.41, 0.45]
    crossing = [0.46, 0.22, 0.90, 0.41]
    at_edge = [0.08, 0.2, 0.12, 0.3]
    tracks = [
        {"class": "vehicle", "boxes": [{"frame": 0, "box": box}]}
        for box in (object_box, object_box, crossing, at_edge)
    ]
    clip = {"width": 800, "height": 400, "frames": [{}], "tracks": tracks}
    detector = [{"class": "vehicle", "boxes": [{"frame": 0, "box": crossing, "score": 0.90}]}]
    [row], _, _ = full_frame_search(clip, detector, 0.3, {0: [("vehicle", object_box)] * 2})
    assert row["target"] == [{"decision": "add", "class": "vehicle", "box": [190, 200, 410, 450]}]
    x, y, r, b = row["region"]
    assert x < 64 and y < 80 and r > 720 and b > 180
    prompt, paths = search_inputs([frame], tmp_path, row)
    assert "relative to the full frame, not the zoom" in prompt
    assert "[460, 220, 900, 410]" in prompt
    with Image.open(paths[0]) as full, Image.open(paths[1]) as zoom:
        assert full.size == (800, 400)
        assert max(zoom.size) >= 896
        assert zoom.height == pytest.approx(zoom.width * (b - y) / (r - x), abs=1)


def test_fix_zoom_contains_both_proposal_and_full_target(tmp_path):
    frame = tmp_path / "source.jpg"
    source = Image.new("RGB", (800, 400))
    source.paste("red", (320, 100, 360, 140))
    source.save(frame)
    track = {"id": "T1", "class": "vehicle", "boxes": [{"frame": 0, "box": [0.1, 0.25, 0.15, 0.35]}]}
    target = {"decision": "fix_box", "frame": 0, "box": [100, 250, 450, 350]}
    _, (_, zoom) = proposal_inputs([frame], tmp_path, track, "fix_box", target, [])
    with Image.open(zoom) as detail:
        assert max(detail.size) >= 448
        colors = detail.getcolors(detail.width * detail.height)
        assert any(r > 220 and g < 40 for _, (r, g, _) in colors)
        assert any(g > 160 and r < 100 for _, (r, g, _) in colors)


def test_activity_requires_a_joint_labelled_keyframe():
    event = {"type": "person_talks_to_person", "actor_track_ids": ["a", "b"], "evidence_frames": [0, 1]}
    context = {
        "mapping": {"T1": "a", "T2": "b"},
        "tracks": [{"id": "T1", "boxes": [{"frame": 0}]}, {"id": "T2", "boxes": [{"frame": 1}, {"frame": 2}]}],
        "clip": {"events": [event]},
    }
    assert visible_activities(context) == ([], 1)
    context["tracks"][0]["boxes"].append({"frame": 1})
    context["clip"]["events"].append(event)
    assert visible_activities(context) == (
        [{"type": event["type"], "actor_track_ids": ["T1", "T2"], "start": 0, "end": 1}],
        0,
    )


def test_sft_trial_interleaves_sizes_before_repeating_a_band():
    rows = [
        {"band": "<40", "clip": "a"},
        {"band": "<40", "clip": "b"},
        {"band": "40–<100", "clip": "a"},
        {"band": "≥100", "clip": "a"},
    ]
    assert {row["band"] for row in balanced(rows)[:3]} == {"<40", "40–<100", "≥100"}


def test_event_scoring_ignores_unannotated_frames_and_keeps_gaps(tmp_path):
    activities = tmp_path / "activities.yml"
    activities.write_text(
        "- {act: {id2: 123, act2: {person_rides_bicycle: 1}, "
        "timespan: [{tsr0: [10, 11]}, {tsr0: [14, 15]}], actors: [{id1: 456}]}}\n"
        "- {act: {id2: 789, act2: {person_rides_bicycle: 1}, "
        "timespan: [{tsr0: [50, 60]}], actors: [{id1: 456}]}}\n"
    )
    events = load_events(activities, range(10, 16, 2))
    assert events == [
        {
            "id": "123",
            "type": "person_rides_bicycle",
            "source_windows": [[10, 11], [14, 15]],
            "actor_track_ids": ["456"],
            "evidence_frames": [0, 2],
        }
    ]
    predictions = [
        {"type": events[0]["type"], "evidence_frames": [0, 1]},
        {"type": "person_puts_down_object", "evidence_frames": [1, 2]},
    ]
    assert score_events({"clip": events}, {"clip": predictions}) == {
        "annotated_labels": 2,
        "predicted_labels": 2,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
    }


@pytest.mark.parametrize("api_key", [None, "test-token"])
def test_falcon_normalizes_wire_boxes_and_keeps_unknown_usage(monkeypatch, tmp_path, api_key):
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"mock image")

    def respond(request, timeout):
        assert request.get_header("Authorization") == (f"Bearer {api_key}" if api_key else None)
        assert json.loads(request.data) == {
            "image": {"base64": "bW9jayBpbWFnZQ=="},
            "query": "person",
            "task": "detection",
        }
        return io.BytesIO(
            b'{"image_width": 100, "image_height": 50, "masks":[{"bbox":[10,5,30,15]}],"input_tokens":12}'
        )

    monkeypatch.setattr("alive_labeler.falcon.urlopen", respond)
    assert falcon_detector("http://localhost/v1/predictions", api_key=api_key)(image, "person") == Detection(
        [{"box": BOX}], 12
    )


def test_falcon_can_limit_detection_image_and_tokens(monkeypatch, tmp_path):
    image = tmp_path / "frame.jpg"
    Image.new("RGB", (100, 50)).save(image)
    image_sizes = []

    def respond(request, timeout):
        payload = json.loads(request.data)
        assert payload["max_tokens"] == 128
        with Image.open(io.BytesIO(base64.b64decode(payload["image"]["base64"]))) as resized:
            image_sizes.append(resized.size)
        return io.BytesIO(b'{"image_width":50,"image_height":25,"masks":[]}')

    monkeypatch.setattr("alive_labeler.falcon.urlopen", respond)
    detect = falcon_detector("http://localhost/v1/predictions", image_size=50, max_tokens=128)
    detect(image, "person")
    detect(image, "person", native_resolution=True)
    assert image_sizes == [(50, 25), (100, 50)]
    with Image.open(image) as original:
        assert original.size == (100, 50)


def test_falcon_timeout_identifies_frame_and_query(monkeypatch, tmp_path):
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"mock image")

    def fail(request, timeout):
        raise TimeoutError("read timed out")

    monkeypatch.setattr("alive_labeler.falcon.urlopen", fail)
    with pytest.raises(FalconRequestError, match="frame.jpg, query='person': read timed out"):
        falcon_detector("http://localhost/v1/predictions")(image, "person")


def test_falcon_eval_filters_scores_and_records_clip_usage(tmp_path):
    classes = {"person": "human", "vehicle": "motor vehicle"}
    manifest = tmp_path / "clips.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "classes": classes,
                "clips": [
                    {"id": "a", "frames": [{"file": "0.jpg"}, {"file": "1.jpg"}], "tracks": [track("gt", 0, 1)]}
                ],
            }
        )
    )

    def detect(image, prompt):
        if prompt == "person":
            return Detection(
                [{"box": BOX, "score": 0.8}, {"box": OTHER, "score": 0.49}], 12, 3 if image.name == "0.jpg" else None
            )
        return Detection([], 2, 1)

    def associate(frames):
        return {
            index: [{"frame": frame, **items[index]} for frame, items in enumerate(frames)]
            for index in range(len(frames[0]))
        }

    def predict(frames, definitions, seed):
        assert seed == 17
        return run_falcon(frames, definitions, detect, track=associate)

    result = evaluate(manifest, predict, 1.0, seed=17)
    assert result["map_at_0_5"] == result["precision_at_matched_recall"] == result["idf1"] == 1.0
    assert result["per_clip"]["a"] == {
        "tool_calls": {"detect": 4, "track": 2},
        "input_tokens": 28,
        "output_tokens": None,
    }
    assert result["tokens"] is None


def test_mock_cli_runs_cpu_bytetrack(tmp_path):
    pytest.importorskip("supervision")
    manifest = tmp_path / "clips.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "classes": {"person": "human", "vehicle": "motor vehicle"},
                "clips": [
                    {"id": "a", "frames": [{"file": "0.jpg"}, {"file": "1.jpg"}], "tracks": [track("gt", 0, 1)]}
                ],
            }
        )
    )
    output = subprocess.check_output(
        [sys.executable, "-m", "alive_labeler.eval", "--model", "mock", "--data", str(manifest), "--seed", "17"],
        text=True,
    )
    mock = json.loads(output)
    assert mock["idf1"] == pytest.approx(2 / 3)
    assert mock["tool_calls"] == {"detect": 4, "track": 2}
    assert mock["tokens"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
