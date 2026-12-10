import argparse
import json
import os
from collections import Counter
from pathlib import Path
from time import monotonic

from alive_labeler.budget import check_router_budget
from alive_labeler.draft import Draft
from alive_labeler.eval import evaluate
from alive_labeler.export import selected_trace, white_circle_row
from alive_labeler.falcon import falcon_detector, run_falcon
from alive_labeler.review import OutputBudgetError, harness_mode, model_context_window, run_review

QWEN = "Qwen/Qwen3-VL-4B-Instruct"
TEACHER = "qwen/qwen3.8-27b"
GEMINI = "google/gemini-4-neon"
OPENROUTER = "https://openrouter.ai/api/v1"
STRICT = {"require_parameters": True, "enforce_distillable_text": True, "max_price": {"prompt": 1, "completion": 3}}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def usage_total(values):
    return None if any(value is None for value in values) else sum(values)


def review_usage(messages, detections):
    tools = Counter(msg["toolName"] for msg in messages if msg["role"] == "toolResult")
    usage = [msg["usage"] for msg in messages if msg["role"] == "assistant"]
    inputs = [u["input"] + u["cacheRead"] + u["cacheWrite"] for u in usage]
    outputs = [u["output"] for u in usage]
    costs = [u["cost"]["total"] if u["cost"].get("totalFromProvider") else None for u in usage if u["totalTokens"]]
    return {
        "tool_calls": dict(tools),
        "input_tokens": usage_total([*inputs, *(d.input_tokens for d in detections)]),
        "output_tokens": usage_total([*outputs, *(d.output_tokens for d in detections)]),
        "router_cost_usd": usage_total(costs),
    }


def no_teacher_route(messages):
    return any(
        m["role"] == "assistant" and m.get("errorMessage") == "Strict teacher route unavailable" for m in messages
    )


def review_clip(
    frames,
    times,
    classes,
    detect,
    output,
    *,
    url,
    model,
    provider=None,
    send_reasoning_control=True,
    clip_id=None,
    allow_fallback=False,
    comparison_only=False,
    context_window=None,
):
    detections = []

    def record_detection(frame, prompt, **options):
        result = detect(frame, prompt, **options)
        detections.append(result)
        return result

    def review(directory, policy):
        draft = Draft(frames, times, classes, record_detection)
        error = None
        try:
            result = run_review(
                draft,
                directory,
                url=url,
                model=model,
                mode="custom",
                provider=policy,
                send_reasoning_control=send_reasoning_control,
                clip_id=clip_id,
                comparison_only=comparison_only,
                context_window=context_window,
            )
        except OutputBudgetError as exc:
            result, error = None, str(exc)
            print(f"{clip_id}: {error}", flush=True)  # noqa: T201
        trace = directory / "session.jsonl"
        messages = [e["message"] for e in selected_trace(trace) if e["type"] == "message"]
        if not comparison_only:
            write_json(directory / "white-circle.json", white_circle_row(trace))
        if comparison_only:
            write_json(directory / "trace-metadata.json", {"purpose": "comparison_only", "training_eligible": False})
        elif policy:
            write_json(
                directory / "trace-metadata.json",
                {"training_eligible": policy.get("enforce_distillable_text", False), "provider_routing": policy},
            )
        return result, messages, error

    directory = output / "strict" if provider else output
    labels, messages, error = review(directory, provider)
    training_eligible = False if comparison_only else (True if provider else None)
    if provider and labels is None and no_teacher_route(messages):
        training_eligible = False
        if allow_fallback:
            labels, fallback_messages, error = review(
                output / "fallback",
                {k: v for k, v in provider.items() if k not in {"require_parameters", "enforce_distillable_text"}},
            )
            messages += fallback_messages
    if labels is not None:
        write_json(output / "labels.json", labels)
    errors = [m.get("errorMessage") for m in messages if m["role"] == "assistant" and m.get("errorMessage")]
    if error:
        errors.append(error)
    prediction = {
        **(labels if labels is not None else {"tracks": [], "events": []}),
        **review_usage(messages, detections),
        "submitted": labels is not None,
        "training_eligible": training_eligible,
        "model_errors": errors,
        "successful_detection_calls": len(detections),
    }
    return prediction


def run_pilot(
    manifest,
    directory,
    *,
    arm,
    detect,
    qwen_url=None,
    qwen_model=QWEN,
    teacher_model=TEACHER,
    send_reasoning_control=True,
    qwen_rate=1.0,
    allow_fallback=False,
    router_budget=None,
    context_window=None,
):
    data = json.loads(manifest.read_text())
    clips = data["clips"]
    directory.mkdir(parents=True, exist_ok=False)
    router_model = {"teacher": teacher_model, "gemini": GEMINI}.get(arm)
    if router_model:
        os.environ["ALIVE_LABELER_API_KEY"] = os.environ["INTEL_OPENROUTER_API_KEY"]
    if arm != "falcon":
        url, model = (OPENROUTER, router_model) if router_model else (qwen_url, qwen_model)
        if context_window is None:
            context_window = model_context_window(url, model)
    check_router_budget([], len(clips), router_budget)
    classes = data["classes"]

    def run(clip):
        output = directory / clip["id"]
        frames = [manifest.parent / f["file"] for f in clip["frames"]]
        start = monotonic()
        if arm == "falcon":
            output.mkdir()
            detection_log = []

            def logged_detect(frame, prompt):
                started = monotonic()
                result = detect(frame, prompt)
                detection_log.append(
                    {
                        "frame": frames.index(frame),
                        "prompt": prompt,
                        "boxes": result.boxes,
                        "seconds": monotonic() - started,
                    }
                )
                return result

            result = run_falcon(frames, classes, logged_detect)
            result["events"] = []
            write_json(output / "detections.json", detection_log)
        else:
            times = [f["time_s"] for f in clip["frames"]]
            result = review_clip(
                frames,
                times,
                classes,
                detect,
                output,
                url=url,
                model=model,
                provider=STRICT if arm == "teacher" else None,
                send_reasoning_control=send_reasoning_control,
                clip_id=clip["id"],
                allow_fallback=allow_fallback,
                comparison_only=arm == "gemini",
                context_window=context_window,
            )
        result["elapsed_s"] = monotonic() - start
        write_json(output / "prediction.json", result)
        print(  # noqa: T201
            f"{arm} {clip['id']}: submitted={result.get('submitted', 'n/a')}, "
            f"tracks={len(result['tracks'])}, calls={result['tool_calls']}",
            flush=True,
        )
        return clip["id"], result

    started = monotonic()
    results = {}
    for clip in clips:
        clip_id, result = run(clip)
        results[clip_id] = result
        if router_budget is not None:
            check_router_budget([r["router_cost_usd"] for r in results.values()], len(clips), router_budget)
    wall_s = monotonic() - started
    summary = evaluate(manifest, None, 0.5, 0, reviewed=lambda clip, _: results[clip], stationary_ignore=True)
    router_cost = usage_total([r["router_cost_usd"] for r in results.values()]) if router_model else 0.0
    gpu_cost = wall_s * (0.8 + (qwen_rate if arm == "qwen" else 0)) / 3600
    summary.update(
        arm=arm,
        model=qwen_model if arm == "qwen" else router_model,
        harness=harness_mode() if arm != "falcon" else None,
        context_window=context_window,
        max_turns=int(os.environ.get("ALIVE_LABELER_MAX_TURNS", "12")) if arm != "falcon" else None,
        valid_submissions=sum(p["submitted"] for p in results.values()) if arm != "falcon" else None,
        wall_seconds=wall_s,
        estimated_l4_instance_hours=wall_s / 3600,
        estimated_gpu_cost_usd=gpu_cost,
        router_reported_cost_usd=router_cost,
        estimated_cost_per_clip_usd=(router_cost + gpu_cost) / len(results) if router_cost is not None else None,
        no_submission_clips=[clip for clip, p in results.items() if p.get("submitted") is False],
    )
    if arm == "gemini":
        summary.update(
            purpose="comparison_only",
            training_eligible=False,
            router_cost_per_clip_usd=router_cost / len(results) if router_cost is not None else None,
        )
    write_json(directory / "metrics.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run one arm of the five-clip MEVA pilot")
    parser.add_argument("--arm", required=True, choices=("falcon", "qwen", "teacher", "gemini"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--falcon-url", required=True)
    parser.add_argument("--falcon-native", action="store_true", help="Send full-resolution frames to Falcon")
    parser.add_argument("--qwen-url")
    parser.add_argument("--qwen-model", default=QWEN)
    parser.add_argument("--teacher-model", default=TEACHER, help="OpenRouter model for the teacher arm")
    parser.add_argument(
        "--omit-reasoning-control", action="store_true", help="Do not send reasoning control to a non-reasoning model"
    )
    parser.add_argument("--qwen-rate", type=float, default=1.0, help="Qwen endpoint USD per hour")
    parser.add_argument("--context-window", type=int, help="Context limit if /models does not advertise it")
    parser.add_argument(
        "--strict-teacher", action="store_true", default=True, help="Require distillable routing (default)"
    )
    parser.add_argument("--allow-teacher-fallback", action="store_false", dest="strict_teacher")
    parser.add_argument(
        "--router-budget", type=float, help="Stop when projected OpenRouter spend exceeds this USD amount"
    )
    args = parser.parse_args()
    if args.arm == "qwen" and not args.qwen_url:
        parser.error("--qwen-url is required for the qwen arm")
    if args.router_budget is not None and args.arm not in ("teacher", "gemini"):
        parser.error("--router-budget requires an OpenRouter arm")
    detect = falcon_detector(
        args.falcon_url,
        api_key=os.environ["ALIVE_LABELER_FALCON_API_KEY"],
        image_size=None if args.falcon_native else 512,
        max_tokens=128,
    )
    run_pilot(
        args.data,
        args.output,
        arm=args.arm,
        detect=detect,
        qwen_url=args.qwen_url,
        qwen_model=args.qwen_model,
        teacher_model=args.teacher_model,
        send_reasoning_control=not args.omit_reasoning_control,
        qwen_rate=args.qwen_rate,
        allow_fallback=not args.strict_teacher,
        router_budget=args.router_budget,
        context_window=args.context_window,
    )


if __name__ == "__main__":
    main()
