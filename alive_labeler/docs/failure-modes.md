# Candidate White Circle tests

Use the selected Pi session and its draft snapshots. Count observable failures, not whether the
model gave a persuasive explanation. These are local trace checks; nothing was uploaded or scored
by White Circle. Bounding-box accuracy is evaluated separately from tool use.

| Candidate rule | How to count it |
| --- | --- |
| Emit valid tool JSON. | Count tool results with JSON parse errors or a tool call whose arguments were truncated at the output limit. Link each result to its assistant call ID. |
| Supply all required arguments. | Count schema and missing-argument errors not already counted as malformed JSON. Compare against the tools in the session header. |
| Stay within the turn's tool-call budget. | Count results refused by the original one-call guard or by the guided/loose cap. Also report the raw call count per assistant message when auditing cap behavior. |
| Supply a valid frame or track selector. | Count results with conflicting selectors, an out-of-range frame, or a nonexistent or empty track. Check track IDs against the prior draft snapshot. |
| Edit only existing observations. | Count `unknown observation` results; check referenced IDs against the prior draft snapshot. |
| Submit before the turn cap. | Count sessions that reached the configured number of assistant turns and had no successful `submit` result. Separate request errors and early exits. |
| Spread detection across relevant keyframes. | Flag a clip when at least two successful frame/query pairs ran and at least 80% targeted one frame. Review visible coverage before treating the flag as a failure. |
| Avoid repeating an unchanged query on the same frame. | Count successful detections after the first with exactly the same frame, class and prompt text in the same session. Reusing a prompt across different frames is not a repeat. |
| Describe the frames before using tools. | In the new modes, count first-turn tool calls rejected by the host and flag a first assistant message with no nonblank text. Manually check that the description supports the queries. |

## Original harness

Counts are per call except for the turn-cap and one-frame columns, which count sessions.
Trace paths below are relative to `alive_labeler/traces/` and are not in Git.

| Run | Malformed JSON | Missing/invalid arguments | Call-limit rejections | Invalid selectors | Unknown observations | Cap without submit | One-frame concentration | Repeated query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `live-meva-serial-teacher` | 0 | 0 | 0 | 2 | 0 | 4/5 | 3/5 | 0 |
| `live-meva-serial-qwen-a10g` | 10 | 12 | 133 | 9 | 4 | 5/5 | 1/5 | 7 |

- Teacher selector errors: `live-meva-serial-teacher/2018-03-07.17-05-01.17-10-01.school.G420/strict/session.jsonl`.
- Teacher cap and concentrated detection: `live-meva-serial-teacher/2018-03-07.17-35-06.17-40-06.school.G339/strict/session.jsonl`.
- 4B JSON, arguments and call limit: `live-meva-serial-qwen-a10g/2018-03-07.16-55-06.17-00-06.school.G336/session.jsonl`.
- 4B unknown observations: `live-meva-serial-qwen-a10g/2018-03-07.16-55-00.17-00-00.admin.G329/session.jsonl`.
- 4B selectors: `live-meva-serial-qwen-a10g/2018-03-07.17-05-01.17-10-01.school.G420/session.jsonl`.
- 4B repeated query and concentration: `live-meva-serial-qwen-a10g/2018-03-07.16-55-00.17-00-00.school.G421/session.jsonl`.

Falcon + ByteTrack does not have an assistant session. Its raw detections are in each clip's
`detections.json`; prompts reused on different frames are deliberate.
