import argparse
import json
from pathlib import Path

ATTACHMENT = "Attached image(s) from tool result:"


def selected_trace(session):
    entries = [json.loads(line) for line in session.read_text().splitlines()]
    if not entries or entries[0]["type"] != "session":
        raise ValueError("expected a selected Pi session")
    return entries


def trace_messages(entries, *, grouped_attachments=False):
    parent = None
    attachments = []
    yield {"role": "system", "content": entries[0]["annotationSystemPrompt"]}
    for entry in entries[1:]:
        if entry["parentId"] != parent:
            raise ValueError("expected a single selected branch")
        parent = entry["id"]
        if entry["type"] != "message":
            continue
        message = entry["message"]
        role = message["role"]
        if role != "toolResult" and attachments:
            yield {"role": "user", "content": [{"type": "text", "text": ATTACHMENT}, *attachments]}
            attachments = []
        parts = message["content"]
        if isinstance(parts, str):
            parts = [{"type": "text", "text": parts}]
        text = (
            "\n".join(part["text"] for part in parts if part["type"] == "text")
            if role == "toolResult"
            else "".join(part["text"] for part in parts if part["type"] == "text")
        )
        images = [
            {"type": "image", "image": f"data:{part['mimeType']};base64,{part['data']}"}
            for part in parts
            if part["type"] == "image"
        ]
        if role == "toolResult":
            yield {"role": "tool", "name": message["toolName"], "tool_call_id": message["toolCallId"], "content": text}
            if grouped_attachments:
                attachments.extend(images)
            elif images:
                yield {"role": "user", "content": [{"type": "text", "text": ATTACHMENT}, *images]}
        elif role == "assistant":
            if message["stopReason"] in ("error", "aborted") and not text:
                continue
            calls = [
                {
                    "type": "function",
                    "id": part["id"],
                    "function": {"name": part["name"], "arguments": part["arguments"]},
                }
                for part in parts
                if part["type"] == "toolCall"
            ]
            yield {"role": "assistant", "content": text, **({"tool_calls": calls} if calls else {})}
        elif role == "user":
            yield {"role": role, "content": [{"type": "text", "text": text}, *images] if images else text}
    if attachments:
        yield {"role": "user", "content": [{"type": "text", "text": ATTACHMENT}, *attachments]}


def tool_specs(header):
    return [
        {"type": "function", "function": {"name": name, **spec}} for name, spec in header["annotationTools"].items()
    ]


def halo_row(session, *, turn=None):
    entries = selected_trace(session)
    if entries[0].get("annotationTrainingEligible") is False:
        raise ValueError("comparison-only sessions are not training-eligible")
    context = entries[0].get("annotationViewContext")
    if context is not None and turn is None:
        raise ValueError("windowed sessions require a target --turn to replay the model's image context")
    if turn is not None:
        turns = [index for index, entry in enumerate(entries) if entry.get("message", {}).get("role") == "assistant"]
        if not 1 <= turn <= len(turns):
            raise ValueError("turn is outside the recorded assistant turns")
        entries = entries[: turns[turn - 1] + 1]
        if context is not None:
            omitted = set(context["omittedToolCallIdsByTurn"][turn - 1])
            for entry in entries[1:]:
                message = entry.get("message", {})
                if message.get("role") == "toolResult" and message["toolCallId"] in omitted:
                    message["content"] = [
                        {"type": "text", "text": context["placeholder"]} if part["type"] == "image" else part
                        for part in message["content"]
                    ]
    messages = list(trace_messages(entries, grouped_attachments=context is not None))
    if turn is not None and messages[-1]["role"] != "assistant":
        raise ValueError("the requested model turn has no assistant response to export")
    if not any(message["role"] == "assistant" for message in messages):
        raise ValueError("no assistant turns to train")
    # JSON string columns preserve mixed message shapes in Arrow.
    return {"conversation": json.dumps(messages), "tools": json.dumps([] if turn == 1 else tool_specs(entries[0]))}


def white_circle_row(session):
    entries = selected_trace(session)
    messages = list(trace_messages(entries))
    for message in messages:
        if isinstance(message["content"], list):
            message["content"] = "\n".join(part["text"] for part in message["content"] if part["type"] == "text")
    split = next((index for index, message in enumerate(messages) if message["role"] == "assistant"), len(messages))
    final = next(
        (
            part["text"]
            for entry in reversed(entries[1:])
            if (message := entry.get("message", {})).get("toolName") == "submit" and not message["isError"]
            for part in message["content"][:1]
            if part["type"] == "text"
        ),
        None,
    )
    return {
        "prompt": messages[:split],
        "completion": messages[split:],
        "final_answer": final,
        "tools": tool_specs(entries[0]),
    }


def main():
    parser = argparse.ArgumentParser(description="Export one selected Pi session")
    parser.add_argument("format", choices=("halo", "white-circle"))
    parser.add_argument("session", type=Path)
    parser.add_argument("--turn", type=int, help="Export the context and response for one 1-indexed assistant turn")
    args = parser.parse_args()
    if args.turn is not None and args.format != "halo":
        parser.error("--turn is supported only for Halo exports")
    row = halo_row(args.session, turn=args.turn) if args.format == "halo" else white_circle_row(args.session)
    print(json.dumps(row, allow_nan=False))  # noqa: T201


if __name__ == "__main__":
    main()
