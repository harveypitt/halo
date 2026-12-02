import argparse
import json
from pathlib import Path

ATTACHMENT = "Attached image(s) from tool result:"


def selected_trace(session):
    entries = [json.loads(line) for line in session.read_text().splitlines()]
    if not entries or entries[0]["type"] != "session":
        raise ValueError("expected a selected Pi session")
    return entries


def trace_messages(entries):
    parent = None
    yield {"role": "system", "content": entries[0]["annotationSystemPrompt"]}
    for entry in entries[1:]:
        if entry["parentId"] != parent:
            raise ValueError("expected a single selected branch")
        parent = entry["id"]
        if entry["type"] != "message":
            continue
        message = entry["message"]
        role = message["role"]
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
            if images:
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


def tool_specs(header):
    return [
        {"type": "function", "function": {"name": name, **spec}} for name, spec in header["annotationTools"].items()
    ]


def halo_row(session):
    entries = selected_trace(session)
    messages = list(trace_messages(entries))
    if not any(message["role"] == "assistant" for message in messages):
        raise ValueError("no assistant turns to train")
    # JSON string columns preserve mixed message shapes in Arrow.
    return {"conversation": json.dumps(messages), "tools": json.dumps(tool_specs(entries[0]))}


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
    args = parser.parse_args()
    export = halo_row if args.format == "halo" else white_circle_row
    print(json.dumps(export(args.session), allow_nan=False))  # noqa: T201


if __name__ == "__main__":
    main()
