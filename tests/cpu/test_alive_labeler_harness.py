import io
import json
import unittest

import pytest

from alive_labeler.harness import LabelingAgent, LabelingError, ModelTurn, ToolCall

BOX = [0.1, 0.2, 0.4, 0.8]
FALSE_POSITIVE = [0.5, 0.2, 0.7, 0.8]
CLASSES = {"person": "A visible human."}


def read_events(trace):
    return [json.loads(line) for line in trace.getvalue().splitlines()]


def replay(*steps):
    turns = iter(steps)

    def step(_messages, _schemas, _seed):
        name, args = next(turns)
        return ModelTurn(call=ToolCall(name, args))

    return step


def skip(*_args):
    raise AssertionError("unexpected backend call")


class LabelingAgentTest(unittest.TestCase):
    def test_reviews_candidates_tracks_only_accepted_and_logs_events(self):
        trace = io.StringIO()
        output = {
            "tracks": [{"id": "1", "class": "person", "boxes": [{"frame": 0, "box": BOX, "score": 0.9}]}],
            "description": "A person stands on the far left.",
        }
        scripted = replay(
            ("detect", {"frame": 0, "class": "person", "text_prompt": "pedestrian"}),
            ("view", {"frame": 0, "box": FALSE_POSITIVE}),
            ("track", {"candidate_ids": ["d0"]}),
            ("submit_labels", output),
        )

        def step(messages, schemas, seed):
            self.assertEqual(seed, 42)
            self.assertEqual(set(schemas), {"detect", "view", "track", "submit_labels"})
            images = [part["image"] for part in messages[1]["content"] if part["type"] == "image"]
            self.assertEqual(images, [{"clip_id": "pilot", "frame": n} for n in range(2)])
            if messages[-1].get("name") == "view":
                self.assertEqual(
                    messages[-1]["content"],
                    {
                        "type": "image",
                        "image": {
                            "clip_id": "pilot",
                            "frame": 0,
                            "box": FALSE_POSITIVE,
                        },
                    },
                )
            turn = scripted(messages, schemas, seed)
            return ModelTurn(turn.call, model="test-model", provider="mock", input_tokens=12, cost_usd=0.01)

        def detect(clip_id, frame, prompt):
            self.assertEqual((clip_id, frame, prompt), ("pilot", 0, "pedestrian"))
            return [{"box": BOX, "score": 0.9}, {"box": FALSE_POSITIVE, "score": 0.7}]

        def track(candidates):
            self.assertEqual(
                candidates,
                [
                    {"id": "d0", "class": "person", "frame": 0, "box": BOX, "score": 0.9},
                ],
            )
            return output["tracks"]

        labels = LabelingAgent(step, detect, track).run("pilot", 2, CLASSES, "test-model", 42, trace)
        self.assertEqual(labels, output)
        events = read_events(trace)
        self.assertEqual([event["seq"] for event in events], list(range(14)))
        self.assertEqual(len({event["run_id"] for event in events}), 1)
        self.assertEqual(events[1]["data"]["cost_usd"], 0.01)
        self.assertEqual(events[1]["data"]["input_tokens"], 12)
        self.assertEqual(events[-1]["data"], {"status": "ok", "labels": output})

    def test_retries_invalid_requests_without_invoking_backends(self):
        trace = io.StringIO()
        output = {"tracks": [], "description": "No people are visible."}
        agent = LabelingAgent(
            replay(
                ("shell", {}),
                ("detect", {"frame": 2, "class": "person", "text_prompt": "person"}),
                ("detect", {"frame": 0, "class": "animal", "text_prompt": "dog"}),
                ("view", {"frame": 0, "box": [0.9, 0.6, 0.1, 0.1]}),
                ("track", {"candidate_ids": ["unknown"]}),
                ("submit_labels", output),
            ),
            skip,
            skip,
        )
        self.assertEqual(agent.run("pilot", 1, CLASSES, "test-model", 0, trace), output)
        failures = [
            event["data"]["result"]["error"]
            for event in read_events(trace)
            if event["kind"] == "tool_result" and "error" in event["data"]["result"]
        ]
        self.assertEqual(failures, ["invalid_tool_call"] * 5)

    def test_rejects_duplicates_and_never_returns_partial_labels(self):
        trace = io.StringIO()
        output = {
            "tracks": [{"id": "1", "class": "person", "boxes": [{"frame": 0, "box": BOX}] * 2}],
            "description": "A person stands in place.",
        }
        agent = LabelingAgent(replay(("submit_labels", output)), skip, skip, max_turns=1)
        with self.assertRaises(LabelingError):
            agent.run("pilot", 1, CLASSES, "test-model", 0, trace)
        self.assertEqual(read_events(trace)[-1]["data"], {"status": "failed", "reason": "turn_limit"})

    def test_tracker_cannot_fabricate_a_frame(self):
        trace = io.StringIO()
        agent = LabelingAgent(
            replay(
                ("detect", {"frame": 0, "class": "person", "text_prompt": "person"}),
                ("track", {"candidate_ids": ["d0"]}),
            ),
            lambda *_: [{"box": BOX}],
            lambda _: [{"id": "1", "class": "person", "boxes": [{"frame": 1, "box": BOX}]}],
            max_turns=2,
        )
        with self.assertRaises(ValueError):
            agent.run("pilot", 2, CLASSES, "test-model", 0, trace)
        self.assertEqual(read_events(trace)[-2]["data"]["result"], {"error": "backend_error"})

    def test_backend_exceptions_are_classified_without_logging_the_message(self):
        trace = io.StringIO()

        def detect(*_):
            raise ValueError("provider debug details")

        agent = LabelingAgent(
            replay(("detect", {"frame": 0, "class": "person", "text_prompt": "pedestrian"})),
            detect,
            skip,
        )
        with self.assertRaises(ValueError):
            agent.run("pilot", 1, CLASSES, "test-model", 0, trace)
        self.assertNotIn("provider debug details", trace.getvalue())
        self.assertEqual(read_events(trace)[-1]["data"], {"status": "failed", "reason": "backend_error"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
