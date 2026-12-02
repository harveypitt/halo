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
| Use only declared tools. | Count tool-not-found results and verify the name against the session's tool list. |
| Submit before the turn cap. | Count sessions that reached the configured number of assistant turns and had no successful `submit` result. Separate request errors and early exits. |
| Submit before ending a successful session. | Count sessions ending below the cap with no successful `submit` and no request error. |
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

## Guided and loose runs

The teacher and 4B modes used the same five clips. The teacher used strict distillable routing.
The coverage and repeat checks count individual successful Falcon queries within each batch.

| Run | Bad JSON | Bad arguments | Call-limit rejections | Invalid selectors | Unknown observations | Unknown tool | Cap without submit | Early exit without submit | One-frame concentration | Repeated query | First-turn tools / missing initial text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `meva-v3-teacher-guided` | 0 | 0 | 0 | 0 | 0 | 1 | 2/5 | 2/5 | 0/5 | 2 | 0 / 0 |
| `meva-v3-teacher-loose` | 0 | 3 | 0 | 0 | 0 | 1 | 0/5 | 2/5 | 2/5 | 3 | 0 / 0 |
| `meva-v3-qwen4b-guided-ready` | 1 | 0 | 0 | 0 | 0 | 0 | 0/5 | 5/5 | 1/5 | 1 | 0 / 0 |
| `meva-v3-qwen4b-loose-ready` | 1 | 15 | 0 | 0 | 1 | 0 | 1/5 | 3/5 | 0/5 | 0 | 0 / 0 |

- Guided cap, repeated query and undeclared `accept` tool: `meva-v3-teacher-guided/2018-03-07.17-35-06.17-40-06.school.G339/strict/session.jsonl`.
- Guided early exit: `meva-v3-teacher-guided/2018-03-07.16-55-06.17-00-06.school.G336/strict/session.jsonl`.
- Loose summary-length error and concentrated detection: `meva-v3-teacher-loose/2018-03-07.16-55-00.17-00-00.school.G421/strict/session.jsonl`.
- Loose summary-length error, concentrated detection and a repeated query: `meva-v3-teacher-loose/2018-03-07.17-35-06.17-40-06.school.G339/strict/session.jsonl`.
- Loose early exit and undeclared `link` tool: `meva-v3-teacher-loose/2018-03-07.16-55-06.17-00-06.school.G336/strict/session.jsonl`.
- 4B guided malformed detection JSON: `meva-v3-qwen4b-guided-ready/2018-03-07.16-55-00.17-00-00.school.G421/session.jsonl`.
- 4B guided early exit, concentrated detection and repeated query: `meva-v3-qwen4b-guided-ready/2018-03-07.16-55-06.17-00-06.school.G336/session.jsonl`.
- 4B loose unknown observation: `meva-v3-qwen4b-loose-ready/2018-03-07.16-55-06.17-00-06.school.G336/session.jsonl`.
- 4B loose argument errors and cap: `meva-v3-qwen4b-loose-ready/2018-03-07.17-05-01.17-10-01.school.G420/session.jsonl`.
- 4B loose malformed detection JSON and early exit: `meva-v3-qwen4b-loose-ready/2018-03-07.17-35-06.17-40-06.school.G339/session.jsonl`.

The first 4B and 8B guided and loose attempts had five request errors each before any
model output. They do not count as missing descriptions or model behavior failures. One example:
`meva-v3-qwen8b-guided/2018-03-07.16-55-06.17-00-06.school.G336/session.jsonl`.

## Procedure runs

Check whether the first successful detection batch has every class/keyframe pair with its
generic prompt. Compare its arguments against the session's class catalog and prompt mapping.
Track length stops separately from the harness turn cap by checking the final assistant
`stopReason` and counting assistant turns.

The teacher used the complete 24-query batch on three of five clips. It skipped detection
on G421 and sent an empty batch followed by a single query on G420. It submitted both.
It made five invalid track lookups on G329 but submitted on turn 12. No session exhausted the
turn cap without submitting. Two sessions stopped early with `stopReason: length`.

- Length stops: `meva-procedure-teacher-ready/2018-03-07.16-55-06.17-00-06.school.G336/strict/session.jsonl`
  after `track` and `meva-procedure-teacher-ready/2018-03-07.17-35-06.17-40-06.school.G339/strict/session.jsonl`
  after `view_frame`.
- Invalid track lookups: `meva-procedure-teacher-ready/2018-03-07.16-55-00.17-00-00.admin.G329/strict/session.jsonl`.
- Empty detection batch: `meva-procedure-teacher-ready/2018-03-07.17-05-01.17-10-01.school.G420/strict/session.jsonl`.

4B completed the 24-query first detection batch on two clips. On three clips it sent 21
queries and omitted the eighth keyframe. No clip submitted. Two ended with a length stop,
two with a model request error, and one reached the turn cap after four calls to the
undeclared `set_scene` tool and three invalid `submit` calls. One edit used an unknown
observation ID. There were no malformed JSON or call-limit errors.

- A 21-query batch followed by a length stop: `meva-procedure-qwen4b/2018-03-07.16-55-00.17-00-00.school.G421/session.jsonl`.
- A full batch after an invalid edit: `meva-procedure-qwen4b/2018-03-07.17-35-06.17-40-06.school.G339/session.jsonl`.
- Cap, undeclared tool and bad submit arguments: `meva-procedure-qwen4b/2018-03-07.17-05-01.17-10-01.school.G420/session.jsonl`.

8B completed the 24-query batch on three clips and skipped detection on two. It submitted
G420 with no tracks or events. The four sessions that did not submit include two early text
stops, one length stop and one model request error. No session hit the turn cap. Tool errors
included seven calls to the undeclared `set_scene` tool, five invalid `submit` calls, and
three invalid `edit` calls. There were no malformed JSON or call-limit errors.

- Length stop, undeclared tool and bad submit arguments: `meva-procedure-qwen8b/2018-03-07.16-55-00.17-00-00.admin.G329/session.jsonl`.
- Request error after a full batch: `meva-procedure-qwen8b/2018-03-07.17-35-06.17-40-06.school.G339/session.jsonl`.
- Empty successful submission: `meva-procedure-qwen8b/2018-03-07.17-05-01.17-10-01.school.G420/session.jsonl`.

### Higher output cap and standalone finalization tools

The strict teacher used both dedicated finalization tools on three clips and attempted
no undeclared tools. It submitted two clips. G336 stopped after the full Falcon batch;
G339 had a length stop after five edits; G329 used turn 12 on `validate` instead of
`submit`. On G329, validation found an event actor without a box on an evidence frame.

- Full batch and early text stop: `meva-procedure-8k-teacher/2018-03-07.16-55-06.17-00-06.school.G336/strict/session.jsonl`.
- Length stop: `meva-procedure-8k-teacher/2018-03-07.17-35-06.17-40-06.school.G339/strict/session.jsonl`.
- Cap and event-evidence validation: `meva-procedure-8k-teacher/2018-03-07.16-55-00.17-00-00.admin.G329/strict/session.jsonl`.

4B did not call `detect` or `submit` on any clip. Four sessions ended with a length stop
after four frame views, and G339 hit the turn cap. G339 used the dedicated scene and
event setters but also tried the undeclared `add` tool five times and used one unknown
observation ID in an edit.

- Repeated frame views and length stop: `meva-procedure-8k-qwen4b/2018-03-07.16-55-06.17-00-06.school.G336/session.jsonl`.
- Undeclared `add` and cap without submit: `meva-procedure-8k-qwen4b/2018-03-07.17-35-06.17-40-06.school.G339/session.jsonl`.
