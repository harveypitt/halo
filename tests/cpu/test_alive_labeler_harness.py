import base64
import io
import json
import shutil
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest
from PIL import Image

from alive_labeler.correction import apply_ops, assess_fix, frame_reply, recall_by_height
from alive_labeler.detector_review import edit_statistics
from alive_labeler.draft import TOOLS, Draft, InvalidCall
from alive_labeler.eval import reviewed_prediction
from alive_labeler.export import halo_row, white_circle_row
from alive_labeler.falcon import Detection, FalconRequestError
from alive_labeler.pilot import review_clip
from alive_labeler.review import QWEN_KEYFRAME_MAX_PIXELS, SYSTEM, run_review
from alive_labeler.taxonomy import ACTIVITIES, class_catalog

BOX = [0.1, 0.2, 0.4, 0.8]
OTHER = [0.5, 0.2, 0.7, 0.8]
CLASSES = {"person": "A visible human.", "bike": "A bicycle."}
DETECT = {"requests": [{"frame": 0, "prompt": {"class": "person", "text": "pedestrian"}}]}
SCENE = {
    "title": "Person — near gate",
    "summary": "One person stands near the gate.",
    "level": 1,
    "level_reason": "Routine standing",
    "who": "One person",
    "where": "Near gate",
    "what": "00:00 standing",
    "image_quality": "observe",
    "image_conditions": "Daylight",
    "status_at_end": "still on scene",
    "next_action": "none",
    "detector_notes": "Rejected a false positive",
}


def test_two_detector_workflow_keeps_candidates_private_until_read(tmp_path):
    frame = tmp_path / "frame.png"
    Image.new("RGB", (100, 100)).save(frame)
    calls = []

    def coco(path, index, classes):
        assert (path, index, classes) == (frame, 0, {"person": "person"})
        return [
            {"class": "person", "boxes": [{"box": BOX, "score": 0.7}]},
            {"class": "person", "boxes": [{"box": OTHER, "score": 0.05}]},
        ]

    def falcon(path, query, *, native_resolution=False):
        with Image.open(path) as image:
            calls.append((image.size, query, native_resolution))
        return Detection([{"box": [0.2, 0.2, 0.8, 0.8]}], 2, 2)

    draft = Draft([frame], [0], CLASSES, falcon, tracker=lambda _: {}, detect_coco=coco)

    def call(name, args):
        return draft.call(name, args, procedure=True, native_box_format="gemini")

    with pytest.raises(InvalidCall, match="before track"):
        call("track", {})
    with pytest.raises(InvalidCall):
        call("read_file", {"path": "../coco_classes.json"})
    assert "person" in json.loads(call("read_file", {"path": "coco_classes.json"})["text"])
    assert call("detect_coco", {"frames": [0], "classes": ["person"]})["counts"]["candidate"] == 1
    call("track", {})
    assert json.loads(call("read_file", {"path": "draft_boxes.json", "frame": 0})["text"])[0]["score"] == 0.7
    candidate = json.loads(call("read_file", {"path": "draft_boxes.json", "frame": 0, "candidates": True})["text"])
    assert candidate[0]["score"] == 0.05
    assert len(draft._tracks(draft.state)) == 1
    call("edit", {"ops": [{"op": "accept", "id": candidate[0]["id"]}]})
    before = draft.state["observations"]
    call(
        "detect_falcon",
        {"frame": 0, "class": "person", "prompt": "hardhat in distance", "box_2d": [0, 700, 500, 1000]},
    )
    assert calls == [((30, 50), "hardhat in distance", True)]
    assert draft.state["observations"]["3"]["box"] == pytest.approx([0.76, 0.1, 0.94, 0.4])
    call("edit", {"ops": [{"op": "reject", "ids": ["1", "2"]}]})
    truth = [{"id": "gt", "class": "person", "boxes": [{"frame": 0, "box": BOX}]}]
    assert edit_statistics(before, draft.state["observations"], truth) == ([], {"wrong": 1, "correct": 1})


@pytest.fixture
def draft(tmp_path):
    frames = [tmp_path / f"{index}.png" for index in range(2)]
    for path in frames:
        Image.new("RGB", (96, 96), "blue").save(path)

    def detect(_path, text):
        assert text == "pedestrian"
        return Detection([{"box": BOX}, {"box": OTHER}])

    def tracker(frames):
        return {8: [item for items in frames for item in items]} if any(frames) else {}

    return Draft(frames, [0, 0.5], CLASSES, detect, tracker)


def test_submit_drops_only_events_with_inconsistent_evidence(draft):
    draft.call("detect", DETECT, procedure=True)
    draft.call("set_scene", {"scene_analysis": SCENE})
    event = {
        "type": "person_rides_bicycle",
        "start_s": 0,
        "end_s": 0.5,
        "actor_track_ids": ["1"],
        "evidence_frames": [0],
    }
    missing_actor = {**event, "evidence_frames": [1]}
    bad_span = {**event, "end_s": 1}
    draft.call("set_events", {"events": [missing_actor, bad_span, event]})
    with pytest.raises(InvalidCall, match="event span"):
        draft.call("submit", {})
    assert not draft.submitted
    assert draft.state["events"] == [missing_actor, bad_span, event]
    draft.call("set_events", {"events": [missing_actor, event]})
    preview = draft.call("validate", {})
    assert preview["valid"]
    assert draft.state["events"] == [missing_actor, event]
    result = draft.call("submit", {})
    assert draft.submitted
    assert result["events"] == [event]
    assert len(result["tracks"]) == 2
    assert result["dropped_events"] == [
        {"event": missing_actor, "reason": "each event actor needs a track observation on an evidence frame"}
    ]
    assert preview["would_drop_events"] == result["dropped_events"]
    assert draft.output() == result


def test_fixed_frame_corrections_are_native_and_atomic(draft):
    draft.call("detect", DETECT, procedure=True)
    original = dict(draft.state["observations"]["1"])
    ops = [
        {"op": "fix_box", "id": "1", "box_2d": [200, 100, 800, 300]},
        {"op": "add", "class": "bike", "box_2d": [200, 500, 800, 700]},
        {"op": "reject", "id": "2"},
    ]
    with pytest.raises(ValueError, match="from this frame"):
        apply_ops(draft, 1, ops, "gemini")
    assert draft.state["observations"]["1"] == original
    apply_ops(draft, 0, ops, "gemini")
    corrected = draft.state["observations"]
    assert corrected["1"]["track"] == original["track"]
    assert corrected["1"]["box"] == [0.1, 0.2, 0.3, 0.8]
    assert corrected["2"]["status"] == "rejected"
    assert corrected["3"]["box"] == OTHER
    truth = [{"id": "gt", "class": "person", "boxes": [{"frame": 0, "box": corrected["1"]["box"]}]}]
    result = assess_fix(original, corrected["1"], truth)
    assert result == {"truth_id": "gt", "before_iou": pytest.approx(2 / 3), "after_iou": 1, "outcome": "improved"}


@pytest.mark.parametrize(
    ("box_format", "field", "coords"),
    [("qwen", "bbox_2d", [250, 0, 750, 1000]), ("gemini", "box_2d", [0, 250, 1000, 750])],
)
def test_fixed_frame_zoom_returns_numbered_crop_and_preserves_existing_tracks(draft, box_format, field, coords):
    draft.call("detect", DETECT, procedure=True)
    original = dict(draft.state["observations"]["2"])
    calls = []

    def detect(path, prompt, *, native_resolution):
        with Image.open(path) as image:
            calls.append((image.size, prompt, native_resolution))
        return Detection([{"box": [0.5, 0.2, 0.9, 0.8]}, {"box": [0.05, 0.3, 0.25, 0.7]}])

    draft.detector = detect
    request = {"op": "zoom", "frame": 0, field: coords, "prompts": [{"class": "person", "text": "pedestrian"}]}
    ops = [
        {"op": "fix_box", "id": "3", field: [300, 275, 700, 375] if box_format == "gemini" else [275, 300, 375, 700]}
    ]
    replies = iter([request, ops])

    def complete(content):
        reply = next(replies)
        if reply == ops:
            assert "full-frame normalized XYXY" in content[-2]["text"]
            url = content[-1]["image_url"]["url"]
            with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as crop:
                assert crop.size == (48, 96)
            assert draft.state["observations"]["3"]["box"] == pytest.approx([0.275, 0.3, 0.375, 0.7])
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(reply)}}]}

    responses, views = frame_reply(draft, 0, "Review this frame", box_format, complete, zoom=True)
    assert len(responses) == 2
    assert calls == [((48, 96), "pedestrian", True)]
    assert views[0]["result"]["view"] == {"frame": 0, "region": [0.25, 0, 0.75, 1]}
    assert [item["id"] for item in views[0]["result"]["observations"]] == ["3"]
    assert draft.state["observations"]["2"] == original
    apply_ops(draft, 0, ops, box_format)
    assert draft.state["observations"]["3"]["box"] == [0.275, 0.3, 0.375, 0.7]


def test_size_recall_counts_each_prediction_at_most_once():
    small = {"id": "small", "class": "person", "boxes": [{"frame": 0, "box": [0, 0, 0.2, 0.39]}]}
    medium = {"id": "medium", "class": "person", "boxes": [{"frame": 0, "box": [0, 0, 0.2, 0.41]}]}
    clips = [{"id": "clip", "height": 100, "tracks": [small, medium]}]
    assert recall_by_height(clips, {"clip": [medium]}, CLASSES) == {
        "overall": 0.5,
        "<40": 0,
        "40–<100": 1,
        "≥100": None,
    }


def test_draft_edits_are_atomic_and_track_repairs_are_validated(draft):
    call = draft.call
    call("detect", DETECT)
    with pytest.raises(InvalidCall, match="unknown observation"):
        call("edit", {"ops": [{"op": "accept", "id": "1"}, {"op": "reject", "id": "9"}]})
    assert draft.state["observations"]["1"]["status"] == "pending"
    call(
        "edit",
        {
            "ops": [
                {"op": "accept", "id": "1"},
                {"op": "reject", "id": "2"},
                {"op": "add", "frame": 1, "class": "bike", "box": BOX},
                {"op": "relabel", "id": "3", "class": "person"},
                {"op": "fix_box", "id": "3", "box": OTHER},
                {"op": "set_scene", "scene_analysis": SCENE},
            ]
        },
    )
    state = call("track", {})["draft"]
    assert [state["observations"][identifier]["track"] for identifier in ("1", "3")] == ["byte:person:8"] * 2
    state = call("edit", {"ops": [{"op": "split", "track": "byte:person:8", "frame": 1}]})["draft"]
    call("edit", {"ops": [{"op": "merge", "track": state["observations"]["3"]["track"], "into": "byte:person:8"}]})
    event = {
        "type": "person_rides_bicycle",
        "start_s": 0,
        "end_s": 0.5,
        "actor_track_ids": ["byte:person:8"],
        "evidence_frames": [1],
    }
    with pytest.raises(InvalidCall):
        call("edit", {"ops": [{"op": "set_events", "events": [{**event, "type": "loitering"}]}]})
    call("edit", {"ops": [{"op": "set_events", "events": [event]}]})
    assert call("validate", {}) == {"valid": True}
    result = call("submit", {})
    assert result["tracks"] == [
        {
            "id": "byte:person:8",
            "class": "person",
            "boxes": [{"frame": 0, "box": BOX}, {"frame": 1, "box": OTHER}],
            "motion": "moving",
        }
    ]
    assert result["events"] == [event]
    assert result["scene_analysis"] == SCENE


def test_tracker_cannot_create_boxes_and_backend_failure_preserves_state(draft):
    draft.call("edit", {"ops": [{"op": "add", "frame": 0, "class": "person", "box": BOX}]})
    draft.tracker = lambda _frames: {1: [{"id": "forged"}]}
    with pytest.raises(RuntimeError, match="unknown or duplicate"):
        draft.call("track", {})
    assert draft.state["observations"]["1"]["track"] == "1"


def test_class_modes_and_taxonomy():
    catalog = class_catalog("coco")
    assert len(catalog) == 80
    assert (catalog["1"], catalog["90"]) == ("person", "toothbrush")
    assert class_catalog("custom", {"drone": "Visible rotors"}) == {"drone": "Visible rotors"}
    with pytest.raises(ValueError, match="definitions"):
        class_catalog("custom", {"drone": ""})
    assert len(ACTIVITIES) == len(set(ACTIVITIES)) == 37


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="overlays need FFmpeg")
def test_views_render_without_changing_source_or_draft(draft):
    source = draft.frames[0].read_bytes()
    draft.call("edit", {"ops": [{"op": "add", "frame": 0, "class": "person", "box": BOX}]})
    revision = draft.state["revision"]
    frame = draft.call("view_frame", {"frame": 0})["image"]
    crop = draft.call("view_track", {"track": "1"})["image"]
    with Image.open(io.BytesIO(base64.b64decode(frame["data"]))) as image:
        assert image.size == (96, 96)
        assert image.getpixel((10, 20)) != (0, 0, 255)
    with Image.open(io.BytesIO(base64.b64decode(crop["data"]))) as image:
        assert image.size == (160, 160)
        assert image.getpixel((0, 0)) == (0, 0, 255)
    assert draft.frames[0].read_bytes() == source
    assert draft.state["revision"] == revision


@pytest.fixture
def model_server():
    calls, responses = [], []

    class ModelHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path != "/v1/models" or self.headers.get("Authorization") != "Bearer mock":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"mock","max_model_len":32768}]}')

        def do_POST(self):
            if self.headers.get("Authorization") != "Bearer mock":
                self.send_error(401)
                return
            number = len(calls)
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            response = responses[number] if number < len(responses) else ("validate", {})
            choices = [response] if isinstance(response, tuple) else response
            delta = {"role": "assistant"}
            if isinstance(response, str):
                delta["content"] = response
            else:
                delta["tool_calls"] = [
                    {
                        "index": index,
                        "id": f"call-{number}-{index}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                    for index, (name, args) in enumerate(choices)
                ]
            chunk = {
                "id": f"response-{number}",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "mock",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop" if isinstance(response, str) else "tool_calls",
                        "delta": delta,
                    }
                ],
            }
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())

    with HTTPServer(("127.0.0.1", 0), ModelHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", calls, responses
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def pi_installed(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    if not shutil.which("node") or not (root / "alive_labeler/node_modules/@earendil-works/pi-coding-agent").exists():
        pytest.skip("install Pi with npm ci --prefix alive_labeler")
    monkeypatch.setenv("ALIVE_LABELER_API_KEY", "mock")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="overlays need FFmpeg")
def test_pi_session_images_tool_allowlist_and_exports(pi_installed, draft, model_server, tmp_path):
    url, requests, responses = model_server
    responses.extend(
        [
            "A person is visible in the frames.",
            ("detect", DETECT),
            ("view_frame", {"frame": 0}),
            (
                "edit",
                {
                    "ops": [
                        {"op": "accept", "id": "1"},
                        {"op": "reject", "id": "2"},
                        {"op": "set_scene", "scene_analysis": SCENE},
                    ]
                },
            ),
            ("submit", {}),
        ]
    )
    output = tmp_path / "run"
    provider = {"require_parameters": True, "enforce_distillable_text": True}
    labels = run_review(draft, output, url=url, model="mock", mode="custom", provider=provider)
    assert labels["tracks"][0]["boxes"][0]["box"] == BOX
    assert len(requests) == 5
    assert "tools" not in requests[0] and "tool_choice" not in requests[0]
    assert all(request["provider"] == provider for request in requests)
    assert all(request["reasoning"] == {"enabled": False} for request in requests)
    assert requests[0]["messages"][0] == {"role": "system", "content": SYSTEM}
    assert {item["function"]["name"] for item in requests[1]["tools"]} == TOOLS.keys()
    assert [part["type"] for part in requests[0]["messages"][1]["content"]].count("image_url") == 2
    tool, synthetic = requests[3]["messages"][-2:]
    assert tool["role"] == "tool" and tool["tool_call_id"] == "call-2-0"
    assert synthetic["role"] == "user" and synthetic["content"][-1]["type"] == "image_url"
    session = output / "session.jsonl"
    entries = [json.loads(line) for line in session.read_text().splitlines()]
    tool_entry = next(entry for entry in entries if entry.get("message", {}).get("toolName") == "detect")
    snapshot = json.loads((output / "snapshots" / f"{tool_entry['id']}.json").read_text())
    assert snapshot["revision"] == 1
    assert snapshot["observations"]["1"]["status"] == "pending"
    row = halo_row(session)
    messages = json.loads(row["conversation"])
    assert [part["type"] for part in messages[1]["content"]] == ["text", "image", "image"]
    view = next(i for i, message in enumerate(messages) if message.get("name") == "view_frame")
    assert messages[view + 1]["content"][-1]["image"] == synthetic["content"][-1]["image_url"]["url"]
    assert json.loads(white_circle_row(session)["final_answer"])["scene_analysis"] == SCENE
    assert "data:image" not in json.dumps(white_circle_row(session))
    (output / "labels.json").write_text(white_circle_row(session)["final_answer"])
    scored = reviewed_prediction(output, CLASSES)
    assert scored["tool_calls"] == {"detect": 1, "view_frame": 1, "edit": 1, "submit": 1}
    assert scored["scene_analysis"] == SCENE


def test_pi_stops_at_host_turn_cap(pi_installed, draft, model_server, tmp_path, monkeypatch):
    url, requests, _ = model_server
    monkeypatch.setenv("ALIVE_LABELER_MAX_TURNS", "2")
    output = tmp_path / "capped"
    assert run_review(draft, output, url=url, model="mock", mode="custom") is None
    assert len(requests) == 2
    header = json.loads((output / "session.jsonl").read_text().splitlines()[0])
    assert header["annotationContextWindow"] == 32768
    for turn, (entry, request) in enumerate(zip(header["annotationModelRequests"], requests, strict=True), 1):
        field = "max_tokens" if "max_tokens" in request else "max_completion_tokens"
        assert entry == {"turn": turn, field: request[field], "blocked": False}


def test_two_detector_pi_exposes_only_scoped_tools_from_first_turn(pi_installed, draft, model_server, tmp_path):
    url, requests, replies = model_server
    draft.detect_coco = lambda *_: [{"class": "person", "boxes": [{"score": 0.6, "box": BOX}]}]
    replies.extend(
        [
            ("detect_coco", {"frames": [0, 1], "classes": ["person"]}),
            ("track", {}),
            ("read_file", {"path": "draft_boxes.json", "frame": 0}),
            ("set_scene", {"scene_analysis": SCENE}),
            ("submit", {}),
        ]
    )
    calls = []
    result = run_review(
        draft,
        tmp_path / "two-detector",
        url=url,
        model="mock",
        mode="custom",
        on_tool=lambda name, *_: calls.append(name),
    )
    names = {tool["function"]["name"] for tool in requests[0]["tools"]}
    assert {"detect_coco", "detect_falcon", "read_file", "edit"} <= names
    assert not {"detect", "zoom", "read", "bash"} & names
    assert calls == ["detect_coco", "track", "read_file", "set_scene", "submit"]
    assert len(result["tracks"]) == 1
    assert len(result["tracks"][0]["boxes"]) == 2


def test_pi_rejects_a_one_token_request_before_sending(pi_installed, draft, model_server, tmp_path):
    url, requests, _ = model_server
    output = tmp_path / "blocked"
    with pytest.raises(RuntimeError, match=r"only 1 output tokens.*minimum is 1024. Request not sent."):
        run_review(draft, output, url=url, model="mock", mode="custom", context_window=4096)
    assert requests == []
    header = json.loads((output / "session.jsonl").read_text().splitlines()[0])
    assert header["annotationModelRequests"] == [{"turn": 1, "max_completion_tokens": 1, "blocked": True}]


def test_pilot_marks_budget_blocked_clip_as_unsubmitted(pi_installed, draft, model_server, tmp_path, capsys):
    url, requests, _ = model_server
    prediction = review_clip(
        draft.frames,
        draft.times,
        draft.classes,
        draft.detector,
        tmp_path / "blocked",
        url=url,
        model="mock",
        context_window=4096,
        clip_id="local-test",
    )
    assert not prediction["submitted"] and not requests
    assert "minimum is 1024. Request not sent." in prediction["model_errors"][-1]
    assert "local-test: mock turn 1" in capsys.readouterr().out


def test_procedure_nudges_text_only_turns_within_the_turn_cap(
    pi_installed, draft, model_server, tmp_path, monkeypatch
):
    url, requests, responses = model_server
    monkeypatch.setenv("ALIVE_LABELER_HARNESS", "procedure")
    monkeypatch.setenv("ALIVE_LABELER_MAX_TURNS", "4")
    responses.extend(["A person is visible.", "I'll track.", ("track", {}), "Still reviewing."])
    output = tmp_path / "nudged"
    provider = {"require_parameters": True, "enforce_distillable_text": True}
    assert (
        run_review(
            draft, output, url=url, model="mock", mode="custom", provider=provider, send_reasoning_control=False
        )
        is None
    )
    assert len(requests) == 4
    assert all(request["provider"] == provider and "reasoning" not in request for request in requests)
    text = "Continue the procedure: call the next tool."
    nudge = [{"type": "text", "text": text}]
    for request in requests[1:3]:
        assert request["messages"][-1] == {"role": "user", "content": nudge}
    assert requests[3]["messages"][-1]["role"] == "tool"
    entries = [json.loads(line) for line in (output / "session.jsonl").read_text().splitlines()]
    users = [entry["message"]["content"] for entry in entries if entry.get("message", {}).get("role") == "user"]
    assert users[1:] == [nudge, nudge]


def test_pi_aborts_after_first_failed_falcon_request(pi_installed, draft, model_server, tmp_path):
    url, requests, responses = model_server
    responses.extend(["A person is visible.", ("detect", DETECT)])

    def detect(frame, prompt):
        raise FalconRequestError(f"{frame.name}: {prompt}")

    draft.detector = detect
    with pytest.raises(FalconRequestError, match="pedestrian"):
        run_review(draft, tmp_path / "failed", url=url, model="mock", mode="custom")
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("box_format", "field", "native_box"),
    [("qwen", "bbox_2d", [100, 200, 400, 800]), ("gemini", "box_2d", [200, 100, 800, 400])],
)
def test_procedure_tiling_and_native_edits(
    pi_installed, draft, model_server, tmp_path, monkeypatch, box_format, field, native_box
):
    url, requests, responses = model_server
    monkeypatch.setenv("ALIVE_LABELER_HARNESS", "procedure")
    monkeypatch.setenv("ALIVE_LABELER_PROCEDURE_NATIVE_BOX_FORMAT", box_format)
    monkeypatch.setenv("ALIVE_LABELER_PROCEDURE_FINISH", "edit")
    monkeypatch.setenv("ALIVE_LABELER_MAX_TURNS", "4")
    Image.new("RGB", (100, 100)).save(draft.frames[0])
    tiles = iter([(0, 0), (42, 0), (0, 42), (42, 42)])
    corners = []

    def detect(path, prompt, *, native_resolution=False):
        assert prompt == "pedestrian" and native_resolution
        with Image.open(path) as tile:
            assert tile.size == (58, 58)
        left, top = next(tiles)
        corners.append((left, top))
        box = [(47 - left) / 58, (47 - top) / 58, (53 - left) / 58, (53 - top) / 58]
        return Detection([{"box": box, "score": 0.6 + left / 1000}])

    draft.detector = detect
    responses.extend(
        [
            "A person is visible.",
            ("detect", {**DETECT, "tile": True}),
            (
                "edit",
                {
                    "ops": [
                        {"op": "fix_box", "id": "1", field: native_box},
                        {"op": "add", "frame": 1, "class": "person", field: native_box},
                        {"op": "set_scene", "scene_analysis": SCENE},
                    ]
                },
            ),
            ("submit", {}),
        ]
    )
    output = tmp_path / "tiled"
    labels = run_review(draft, output, url=url, model="mock", mode="custom")
    assert corners == [(0, 0), (42, 0), (0, 42), (42, 42)]
    assert len(draft.detections) == 4
    assert [item["boxes"][0]["box"] for item in labels["tracks"]] == [BOX, BOX]
    assert labels["tracks"][0]["boxes"][0]["score"] == pytest.approx(0.642)
    assert field in requests[0]["messages"][0]["content"]
    messages = [json.loads(line).get("message", {}) for line in (output / "session.jsonl").read_text().splitlines()]
    delta = json.loads(
        next(message for message in messages if message.get("toolName") == "detect")["content"][0]["text"]
    )
    assert [item["box"] for item in delta["observations"]] == [[0.47, 0.47, 0.53, 0.53]]


@pytest.mark.parametrize(("mode", "limit"), [("guided", 8), ("loose", 16)])
def test_pi_tool_cap_and_turn_budget(pi_installed, draft, model_server, tmp_path, monkeypatch, mode, limit):
    url, _, responses = model_server
    monkeypatch.setenv("ALIVE_LABELER_HARNESS", mode)
    monkeypatch.setenv("ALIVE_LABELER_MAX_TURNS", "4")
    responses.extend(
        [
            ("detect", DETECT),
            [
                ("detect", {"requests": [DETECT["requests"][0], {**DETECT["requests"][0], "frame": 1}]}),
                ("edit", {"ops": [{"op": "accept", "id": "3"}]}),
            ]
            + [("track", {})] * (limit - 1),
            "Done",
        ]
    )
    output = tmp_path / mode
    assert run_review(draft, output, url=url, model="mock", mode="custom") is None
    assert len(draft.detections) == 2
    assert draft.state["observations"]["3"]["status"] == "accepted"
    messages = [
        entry.get("message", {}) for entry in map(json.loads, (output / "session.jsonl").read_text().splitlines())
    ]
    results = [message for message in messages if message.get("role") == "toolResult"]
    assert [result["isError"] for result in results] == [True] + [False] * limit + [True]
    entries = [
        entry
        for entry in map(json.loads, (output / "session.jsonl").read_text().splitlines())
        if entry.get("message", {}).get("role") == "toolResult"
    ]
    assert [
        json.loads((output / "snapshots" / f"{entry['id']}.json").read_text())["revision"] for entry in entries[:3]
    ] == [0, 1, 2]
    assert json.loads(results[0]["content"][-1]["text"])["turns_remaining"] == 3
    for result in results[1:]:
        budget = json.loads(result["content"][-1]["text"])
        assert budget["turns_remaining"] == 2
        assert ("next" in budget) == (mode == "guided")


def test_gemini_comparison_replaces_prefill_and_disables_training(model_server, tmp_path, monkeypatch):
    url, requests, responses = model_server
    monkeypatch.setenv("ALIVE_LABELER_API_KEY", "mock")
    monkeypatch.setenv("ALIVE_LABELER_HARNESS", "loose")
    monkeypatch.setenv("ALIVE_LABELER_MAX_TURNS", "3")
    responses.extend(["There is a person.", ("track", {}), "Review complete."])
    frame = tmp_path / "frame.png"
    Image.new("RGB", (32, 32)).save(frame)
    draft = Draft([frame], [0], CLASSES, None)
    output = tmp_path / "comparison"
    run_review(draft, output, url=url, model="mock", mode="custom", comparison_only=True)
    assert all("provider" not in request and request["reasoning"] == {"effort": "low"} for request in requests)
    assert [message["role"] for message in requests[1]["messages"]][-2:] == ["assistant", "user"]
    assert requests[2]["messages"][-1]["role"] == "tool"
    session = output / "session.jsonl"
    header = json.loads(session.read_text().splitlines()[0])
    assert header["annotationTracePurpose"] == "comparison_only"
    assert header["annotationTrainingEligible"] is False
    assert header["annotationAssistantPrefillReplacement"] == requests[1]["messages"][-1]["content"]
    with pytest.raises(ValueError, match="not training-eligible"):
        halo_row(session)


def test_procedure_accepts_full_grid_and_exposes_compact_context(
    pi_installed, draft, model_server, tmp_path, monkeypatch
):
    url, requests, responses = model_server
    monkeypatch.setenv("ALIVE_LABELER_HARNESS", "procedure")
    monkeypatch.setenv("ALIVE_LABELER_MAX_TURNS", "6")
    draft.frames *= 4
    draft.times = tuple(index * 0.5 for index in range(8))
    draft.classes["vehicle"] = "A motor vehicle."
    draft.detector = lambda _, __: Detection([{"box": [0.10049, *BOX[1:]]}])
    clip_id = "2018-03-07.16-55-06.17-00-06.school.G336"
    queries = [
        {"frame": frame, "prompt": {"class": label, "text": prompt}}
        for label, prompt in (
            ("person", "person"),
            ("bike", "bicycle, kick scooter or skateboard"),
            ("vehicle", "motor vehicle"),
        )
        for frame in range(8)
    ]
    responses.extend(
        [
            "People, vehicles and bicycles are visible.",
            ("detect", {"requests": queries}),
            ("track", {}),
            (
                "edit",
                {
                    "ops": [
                        {"op": "reject", "track": "byte:bike:8"},
                        {"op": "reject", "ids": ["1", "2"]},
                        {"op": "set_scene", "scene_analysis": SCENE},
                        {"op": "set_events", "events": []},
                    ]
                },
            ),
            [
                ("set_scene", {"scene_analysis": {**SCENE, "title": "Updated scene title"}}),
                (
                    "set_events",
                    {
                        "events": [
                            {
                                "type": "person_rides_bicycle",
                                "start_s": 1,
                                "end_s": 1,
                                "actor_track_ids": ["byte:person:8"],
                                "evidence_frames": [2],
                            }
                        ]
                    },
                ),
            ],
            ("submit", {}),
        ]
    )
    output = tmp_path / "procedure"
    labels = run_review(draft, output, url=url, model="mock", mode="custom", clip_id=clip_id)
    assert len(draft.detections) == 24
    assert all(track["class"] != "bike" for track in labels["tracks"])
    assert sum(len(track["boxes"]) for track in labels["tracks"]) == 14
    assert labels["tracks"][0]["boxes"][0]["box"][0] == 0.10049
    assert labels["scene_analysis"]["title"] == "Updated scene title"
    assert len(labels["events"]) == 1
    assert "tools" not in requests[0]
    assert all(request.get("max_tokens", request.get("max_completion_tokens")) == 8192 for request in requests)
    trace = [json.loads(line) for line in (output / "session.jsonl").read_text().splitlines()]
    assert trace[0]["annotationTools"]["detect"]["parameters"]["properties"]["requests"]["maxItems"] == 24
    prompt = trace[0]["annotationSystemPrompt"]
    assert (
        "SCENE ANALYSIS RULES" in prompt
        and "MANDATORY WHOLE-FRAME REVIEW" in prompt
        and "2. Call detect once" in prompt
    )
    results = {
        message["toolName"]: message["content"]
        for entry in trace
        if (message := entry.get("message", {})).get("role") == "toolResult"
    }
    detect, track, edit = (json.loads(results[name][0]["text"]) for name in ("detect", "track", "edit"))
    assert "draft" not in detect
    assert set(detect["observations"][0]) == {"id", "class", "frame", "status", "track", "box"}
    assert detect["observations"][0]["box"] == BOX
    assert detect["counts"]["accepted"] == 24 and detect["counts"]["pending"] == 0
    assert track["context"]["camera_name"] == "G336" and track["context"]["site_name"] == "school"
    assert track["context"]["clip_duration_s"] == 3.5 and track["context"]["event_start_clip_offset_s"] == 0
    assert track["context"]["detector_summary"]["classes"]["person"] == {"peak_count": 1}
    assert len(edit["observations"]) == edit["counts"]["rejected"] == 10
    budget = json.loads(results["edit"][-1]["text"])
    assert budget["turns_remaining"] == 2 and "set_events" in budget["next"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="overlays need FFmpeg")
def test_procedure_context_replays_the_latest_view_for_each_turn(
    pi_installed, draft, model_server, monkeypatch, tmp_path
):
    monkeypatch.setenv("ALIVE_LABELER_HARNESS", "procedure")
    monkeypatch.setenv("ALIVE_LABELER_PROCEDURE_QWEN_CONTEXT", "1")
    monkeypatch.setenv("ALIVE_LABELER_PROCEDURE_MAX_TOKENS", "4096")
    monkeypatch.setenv("ALIVE_LABELER_PROCEDURE_FINISH", "edit")
    monkeypatch.setenv("ALIVE_LABELER_MAX_TURNS", "5")
    Image.new("RGB", (1920, 1080), "blue").save(draft.frames[0])
    url, requests, responses = model_server
    responses.extend(
        [
            "A quiet scene.",
            ("view_frame", {"frame": 0}),
            ("view_frame", {"frame": 1}),
            ("edit", {"ops": [{"op": "set_scene", "scene_analysis": SCENE}, {"op": "set_events", "events": []}]}),
            ("submit", {}),
        ]
    )
    output = tmp_path / "windowed"
    assert run_review(draft, output, url=url, model="mock", mode="custom") is not None
    assert all(r.get("max_tokens", r.get("max_completion_tokens")) == 4096 for r in requests)
    assert {"set_scene", "set_events"}.isdisjoint(tool["function"]["name"] for tool in requests[1]["tools"])
    first_image = next(
        part["image_url"]["url"]
        for m in requests[0]["messages"]
        if m["role"] == "user"
        for part in m["content"]
        if part["type"] == "image_url"
    )
    with Image.open(io.BytesIO(base64.b64decode(first_image.split(",", 1)[1]))) as image:
        assert image.size == (1504, 832)
        assert image.width * image.height <= QWEN_KEYFRAME_MAX_PIXELS
    third, fourth, fifth = (json.dumps(r["messages"]) for r in requests[2:])
    assert "[Earlier view image omitted.]" not in third
    assert fourth.count("[Earlier view image omitted.]") == fifth.count("[Earlier view image omitted.]") == 1
    assert third.count("data:image/") == fourth.count("data:image/") == fifth.count("data:image/") == 3
    session = output / "session.jsonl"
    context = json.loads(session.read_text().splitlines()[0])["annotationViewContext"]
    assert context["keyframeMaxPixels"] == QWEN_KEYFRAME_MAX_PIXELS
    assert [len(turn) for turn in context["omittedToolCallIdsByTurn"]] == [0, 0, 0, 1, 1]
    with pytest.raises(ValueError, match="require a target"):
        halo_row(session)
    replay = halo_row(session, turn=4)["conversation"]
    assert replay.count("data:image/") == 3 and replay.count(context["placeholder"]) == 1
    assert replay.count(first_image) == 1 and json.loads(replay)[-1]["tool_calls"][0]["function"]["name"] == "edit"
    request_attachment = requests[3]["messages"][-1]["content"][-1]["image_url"]["url"]
    assert json.loads(replay)[-2]["content"][-1]["image"] == request_attachment


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
