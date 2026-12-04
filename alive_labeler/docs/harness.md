# Alive Labeler

Pi runs a headless annotation session against an existing OpenAI-compatible vision endpoint.
Python owns the draft, Falcon Perception detections, ByteTrack association, views and scoring.
The only connection between Pi and Python is a JSONL pipe; the model has no shell, filesystem
or network tool. Pi does not load external extensions, skills, prompt templates, context files
or MCP servers. The annotation prompt replaces Pi's coding prompt.

## Run the pilot

Install Python dependencies, Node 22.19 or newer, and FFmpeg with `drawtext` (libfreetype).
Run these commands from the repository root:

```bash
python -m pip install -r alive_labeler/requirements.txt
npm ci --prefix alive_labeler
python -m alive_labeler.meva --output "$HOME/halo-meva-pilot"
python -m alive_labeler.eval --model mock --data "$HOME/halo-meva-pilot/clips.json" --seed 0
python -m pytest -m cpu tests/cpu/test_alive_labeler_harness.py tests/cpu/test_alive_labeler_eval.py
```

The loader downloads five public MEVA KF1 videos and pinned Kitware annotations. Eight JPEG keyframes
per clip at a stride of 15 decoded frames are the default. The manifest holds source frame indices
and clip-relative seconds derived from the video frame rate. MEVA is by Kitware Inc. and IARPA under
[CC BY 4.0](https://mevadata.org/resources/MEVA-data-license.txt). The pilot selects and re-encodes
frames, projects object classes, normalizes boxes and clips activity evidence to sampled frames.

Set `ALIVE_LABELER_API_KEY` in the environment. Point `--model-url`
at an existing OpenAI-compatible base URL, including `/v1` if the server requires it.
Without `--falcon-url`, review uses a deterministic mock detector; a Falcon run needs its existing
`/v1/predictions` URL. For an authenticated Falcon endpoint, set
`ALIVE_LABELER_FALCON_API_KEY` for both review and evaluation. The output directory must not exist.

```bash
clip=2018-03-07.16-55-06.17-00-06.school.G336
ALIVE_LABELER_MAX_TURNS=12 python -m alive_labeler.review \
  --data "$HOME/halo-meva-pilot/clips.json" --clip "$clip" \
  --output "$HOME/halo-meva-reviews/$clip" --model-url "$MODEL_URL" \
  --falcon-url "$FALCON_URL"
```

The cap defaults to 12 model turns. Invalid calls use a turn. An unsuccessful run saves its
trace and exits without writing a label set. Keep traces and footage outside Git.

Run the three live arms on the same manifest with the existing Falcon and Qwen endpoints.
The teacher arm defaults to strict distillable routing for `qwen/qwen3.8-27b`
on OpenRouter using `INTEL_OPENROUTER_API_KEY`. Non-distillable fallback
requires explicit `--allow-teacher-fallback`.

```bash
for arm in falcon qwen teacher; do
  timeout 45m python -m alive_labeler.pilot \
    --arm "$arm" --data "$HOME/halo-meva-pilot/clips.json" \
    --output "alive_labeler/traces/meva-$arm" \
    --falcon-url "$FALCON_URL" --qwen-url "$MODEL_URL" || break
done
```

All three arms send Falcon one request at a time, with a maximum frame side of 512 px and
a cap of 128 output tokens. Pi still receives the original keyframes. The runner
scores missing submissions as empty labels and reports them separately. It scores precision
at 50% recall only if the predictions reach that recall. The Falcon-only arm does not predict
events. GPU cost estimates use measured wall time at $0.80 per L4-hour, excluding startup
and idle time, plus reported OpenRouter charges when available. White Circle exports stay local.

### Serial pilot results

After the Falcon restart, five consecutive `person` predictions on keyframe 0 of the five
clips returned 6, 3, 1, 13 and 1 boxes, respectively, in 0.38–0.65 seconds each. Falcon
then served all 120 baseline detections and 31 teacher detections without a request failure.
The input manifest SHA-256 was
`28b486ec6339ef2e2654c6e29c65164c824eb877c94e7a60e442a9f2e40ecc11`.

| Original arm | MEVA recall | Strict mAP@0.5 | Stationary-ignore mAP@0.5 | Precision at 50% recall | IDF1 | Event F1 | Tool calls / clip | Tokens / clip | Estimated USD / clip |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Falcon + ByteTrack | 31.63% | 4.09% | 13.82% | Not reached | 21.16% | 0.00% | 27.0 | 14,665.4 | $0.00249 |
| Base Qwen + tools | 0.00% | 0.00% | 0.00% | Not reached | 0.00% | 0.00% | 37.6 | 254,883 | $0.03184 |
| Qwen3.5-397B-A17B teacher + tools | 0.00% | 0.00% | 0.00% | Not reached | 0.00% | 0.00% | 11.8 | 162,344.2 | $0.05549 |

The stationary-ignore column was computed from the saved predictions, without new inference.

Falcon calls per clip were 24 detections and 3 tracking operations. The teacher made
59 tool calls across five clips and used strict OpenRouter routing for all five, with no
fallback. It submitted one clip; the other four hit the 12-turn cap without submitting.
The runner scores those missing submissions as empty. The one submitted clip, G420,
had no MEVA boxes or events in the sampled frames. Falcon does not predict events.

Falcon ran for 56.09 s and the teacher arm for 165.19 s. Estimated active HF cost was
$0.01246 and $0.03671 respectively, plus $0.24075 reported by OpenRouter for the teacher
($0.28992 combined). These estimates exclude startup and idle time and are not HF invoice totals.
The base Qwen row is the A10G rerun after the earlier HTTP 503 attempt. It used the same
manifest and unchanged harness, ran all five clips in 318.39 s, and made no valid submission.
The cost uses the [published AWS rates](https://huggingface.co/docs/inference-endpoints/en/pricing)
of $1.00/hour for Qwen's A10G and $0.80/hour for Falcon's L4, applied to run wall time
($0.15919 total). The runner's raw cost field assumes two L4s and is not used for this row.

#### Base Qwen turns

Each row lists the 12 assistant turns in order. `D`, `E`, `T` and `V` mean detect, edit,
track and view. A multiplier within a turn means the model emitted several calls together;
`×N turns` means the turn pattern repeated. Traces are at
`alive_labeler/traces/live-meva-serial-qwen-a10g/<clip-id>/session.jsonl`.

| Clip | Turns | What prevented submission |
| --- | --- | --- |
| G336 | `D×103 → D → E (×10 turns)` | All 103 first-turn calls failed; turn 2 made the only Falcon request. All ten edits failed on malformed JSON or missing `ops`. |
| G339 | `D×6 → E+T → E (×10 turns)` | No detection reached Falcon; all eleven edits failed on malformed JSON or missing `ops`. |
| G329 | `(D×6 → E → T) ×4 cycles` | Pi blocked all 24 detect calls. The edits referenced unknown observations, and the four successful tracking calls had no boxes to link. |
| G421 | `D (×12 turns)` | All detections ran on frame 0; the final eight used the identical prompt. Twelve observations remained pending. |
| G420 | `D → E → T → V (×9 turns)` | All nine views supplied both a frame and a track and were rejected. |

Of 188 tool results, 20 succeeded, including 14 Falcon detections, all on frame 0.
Of the 168 errors, 133 were blocked by the one-call rule, 22 were malformed JSON or
missing arguments, 4 referenced unknown observations, and 9 gave invalid view selectors.
No clip set a scene or called `validate` or `submit`. The teacher never hit the one-call
guard; its main failure was spending the budget on successful tool calls without finalizing.

Failure examples below use trace paths relative to `alive_labeler/traces/` and frame paths
relative to `$HOME/halo-meva-pilot/keyframes/`. Traces and frames are not in Git.

| Clip | Observation | Trace path | Frame path |
| --- | --- | --- | --- |
| G336, keyframe 0 | Falcon returned 18 `motor vehicle` boxes where MEVA labels no vehicles. Only 3 of 13 annotated people reached IoU 0.5 after tracking. | `live-meva-serial-falcon/2018-03-07.16-55-06.17-00-06.school.G336/detections.json` | `2018-03-07.16-55-06.17-00-06.school.G336/4470-15-8/000000.jpg` |
| G339, keyframe 0 | All seven teacher detections targeted keyframe 0. The teacher spent the last two turns viewing tracks and never submitted. | `live-meva-serial-teacher/2018-03-07.17-35-06.17-40-06.school.G339/strict/session.jsonl` | `2018-03-07.17-35-06.17-40-06.school.G339/1380-15-8/000000.jpg` |
| G420, keyframe 0 | The teacher submitted one person box; the sampled clip contains no annotated person boxes, so the prediction is unmatched by MEVA. | `live-meva-serial-teacher/2018-03-07.17-05-01.17-10-01.school.G420/strict/session.jsonl` | `2018-03-07.17-05-01.17-10-01.school.G420/0-15-8/000000.jpg` |

### Guided, loose and procedure pilot

The teacher and 4B modes and the Falcon + ByteTrack rerun used the same five pilot clips.
All teacher sessions used strict distillable routing without fallback.

| Arm | Submitted | MEVA recall | Strict mAP@0.5 | Stationary-ignore mAP@0.5 | Precision at 50% recall | IDF1 | Event F1 | Calls / clip | Tokens / clip | Estimated USD / clip |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Teacher guided | 1/5 | 0.00% | 0.00% | 0.00% | Not reached | 0.00% | 0.00% | 7.6 | 155,177.4 | $0.06710 |
| Teacher loose | 3/5 | 0.93% | 0.03% | 0.03% | Not reached | 1.67% | 0.00% | 8.0 | 158,987.6 | $0.07978 |
| Teacher procedure | 3/5 | 19.07% | 2.43% | 2.43% | Not reached | 9.06% | 0.00% | 6.6 | 151,579.0 | $0.07029 |
| Teacher procedure, 8,192 tokens and dedicated tools | 2/5 | 1.86% | 0.22% | 0.22% | Not reached | 3.52% | 0.00% | 7.6 | 161,426.6 | $0.08107 |
| Qwen3-VL-4B guided | 0/5 | 0.00% | 0.00% | 0.00% | Not reached | 0.00% | 0.00% | 1.8 | 91,981.2 | $0.07218 |
| Qwen3-VL-4B loose | 1/5 | 0.00% | 0.00% | 0.00% | Not reached | 0.00% | 0.00% | 4.2 | 113,296.8 | $0.02869 |
| Qwen3-VL-4B procedure | 0/5 | 0.00% | 0.00% | 0.00% | Not reached | 0.00% | 0.00% | 5.2 | 170,861.2 | $0.03061 |
| Qwen3-VL-4B procedure, 8,192 tokens and dedicated tools | 0/5 | 0.00% | 0.00% | 0.00% | Not reached | 0.00% | 0.00% | 6.2 | 204,451.4 | $0.02761 |
| Qwen3-VL-8B guided | Unscored | — | — | — | — | — | — | — | — | — |
| Qwen3-VL-8B loose | Unscored | — | — | — | — | — | — | — | — | — |
| Qwen3-VL-8B procedure | 1/5 | 0.00% | 0.00% | 0.00% | Not reached | 0.00% | 0.00% | 7.6 | 103,509.8 | $0.07614 |
| Falcon + ByteTrack | — | 31.63% | 4.09% | 13.82% | Not reached | 21.16% | 0.00% | 27.0 | 14,665.4 | $0.00250 |

Loose submitted two more clips than guided and eliminated the two cap exits. Two clips
still ended without submitting before the cap in each mode. Loose sent 51 Falcon queries
across the five clips, compared with 42 in guided; model-facing calls include rejected
calls and may send multiple detector queries. Loose concentrated detections on one
frame in two clips. The [failure catalogue](failure-modes.md#guided-and-loose-runs)
has trace examples. The recall difference is small, and the five clips do not establish
that loose is generally better.

The first 4B and 8B attempts (five clips per mode) failed before the first model response.
The endpoints returned HTTP 503 on the follow-up health checks. Empty results from
these attempts are not model-quality scores. The 4B table rows are the retries after
health recovered. Guided ran two successful Falcon queries but never submitted.
Loose submitted once, with no tracks, and ran no successful detector queries.
The 8B guided and loose retry was blocked by HTTP 503 at preflight.

Procedure raised teacher recall from 0.93% in loose mode to 19.07% at the same submission
rate. The teacher used the full 24-query batch on three clips, but two of those sessions
ended with a length stop and no submission. It skipped detection and manually added boxes
on G421. Falcon + ByteTrack still led on recall and IDF1. See the
[procedure trace failures](failure-modes.md#procedure-runs).
The 4B procedure run invoked Falcon on all five clips, compared with one in guided and none in
loose, but never submitted valid labels. Two sessions ended on a length stop, two on a model
request error, and one at the harness turn cap.
8B completed the full batch on three clips and submitted G420 with no tracks or events.
Both base models tried to call `set_scene` as a tool instead of using it as an `edit` operation.

In the follow-up, the strict teacher used the dedicated `set_scene` and `set_events` tools
on three clips and submitted two. Recall fell from 19.07% to 1.86%. The 8,192-token cap and
tool changes were tested together. See `alive_labeler/traces/meva-procedure-8k-teacher/`.
4B used the dedicated tools on one clip but never called `detect` or `submit`. Four
sessions ended with a length stop and one hit the turn cap. See
`alive_labeler/traces/meva-procedure-8k-qwen4b/`.

Qwen 4B's `/v1/models` advertised a 32,768-token context, leaving 24,576 prompt tokens
when the full 8,192-token output budget is needed. Procedure prompts exceeded that
threshold after tool images and reached 31,459 tokens. The four length stops occurred on
turns with 31,287–31,459 prompt tokens and one reported output token each. The full
output budget did not fit those turns; the traces do not explain the one-token stops.

#### Teacher regression by clip

The 19.07% run is `alive_labeler/traces/meva-procedure-teacher-ready/`. It used a
4,096-token cap and finalization through `edit`. The 1.86% run is
`alive_labeler/traces/meva-procedure-8k-teacher/`. It used an 8,192-token cap and standalone
finalization. Both used strict routing. Each sequence below begins after turn 1, the
text-only description. A semicolon separates turns; calls joined by `+` shared a turn.
Full batches sent these exact prompts on frames 0–7: `person`, `motor vehicle`, and
`bicycle, kick scooter or skateboard`.

| Clip | 4,096 + edit, from turn 2 | 8,192 + standalone, from turn 2 |
| --- | --- | --- |
| G336 | Full detect; track; length stop (T4). No rejects or finalization. | Same 24 queries and same 238 rounded proposals; text stop (T3). No rejects or finalization. |
| G339 | Full detect; track; edit rejected 46 IDs; view frame 0; length stop (T6). | Track; view frame 0; same 24 queries and same 132 rounded proposals; malformed reject edit (missing `ops`); corrected reject of 42 IDs; edits adding 1, 7 and 8 boxes; length stop (T10). Neither submitted. |
| G329 | Full detect; track; view tracks 1 and 9 on T4–5; invalid views of tracks 2–6 on T6–10; one edit set scene and events; submit T12 (12 matches). | Person-only batch across all 8 frames produced the same 20 person proposals; track; view tracks 1 and 9; invalid views of tracks 2 and 3; view frames 3 and 5; set scene; set two events; validate failed T12 because an event actor had no observation on an evidence frame. No submit. No rejects in either run. |
| G421 | Track; view frame 0; four edits added 96 boxes across frames 0–7; edit set scene; edit set events; submit T10 (29 matches). | Track; view frame 0; one edit added 12 boxes on frame 0; track; view track 1; view tracks 2 + 3 + 4; set scene; set one event; validate passed; submit T11 (4 matches). Neither run called detect or reject. |
| G420 | Empty detect rejected by schema; one person query on frame 0; view frame 0; reject ID 1; track; edit set scene; empty submit T8. | Full detect (8 person proposals); track; reject track `byte:person:1`; set scene; set empty events; empty submit T7. No annotated boxes on either run. |

The measured loss is 37 matches out of 215 labels: 25 from reduced manual frame coverage
on G421, and 12 from G329 failing to submit. G329's standalone writes succeeded but used
separate turns; validation consumed the last turn. G421 changed behavior at turn 5, before
calling either finalization tool. G336 and G339 already contributed zero with the smaller
cap. Their one-token length stops are explained by the [Pi context clamp](#model-context-limits),
which affected both configurations. That clamp does not explain the loss of manual coverage on
G421 or the validation failure on G329. The legacy prompt and tool schemas match the archived
4,096-token arm.

For isolation, set `ALIVE_LABELER_HARNESS=procedure`,
`ALIVE_LABELER_PROCEDURE_MAX_TOKENS=4096|8192`, and
`ALIVE_LABELER_PROCEDURE_FINISH=edit|standalone`. Use the pilot's `--strict-teacher`
flag to prevent provider fallback. Keep the Qwen context changes disabled for those runs.

The table reports the mean and observed min–max over two fresh five-clip runs per
condition. The historical runs are not included in these ranges. All six runs used the
strict route without fallback. Trace directories under `alive_labeler/traces/` are
`meva-isolate-teacher-stand4k-repeat{1,2}`, `meva-isolate-teacher-edit8k-repeat{1,2}`,
and `meva-isolate-teacher-edit4k-repeat{1,2}`.

| Strict teacher configuration | Submitted out of 5 | MEVA recall | Strict mAP@0.5 | Stationary-ignore mAP@0.5 | Precision at 50% recall | IDF1 | Event F1 | Calls / clip | Tokens / clip | Estimated USD / clip |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 + standalone | 1.0 [1–1] | 0.00% [0.00–0.00] | 0.00% [0.00–0.00] | 0.00% [0.00–0.00] | Not reached | 0.00% [0.00–0.00] | 0.00% [0.00–0.00] | 5.5 [5.4–5.6] | 151,490.2 [149,804.6–153,175.8] | $0.06253 [0.05911–0.06596] |
| 8,192 + edit | 1.5 [0–3] | 10.93% [0.00–21.86] | 1.11% [0.00–2.22] | 1.42% [0.00–2.85] | Not reached | 6.77% [0.00–13.54] | 0.00% [0.00–0.00] | 4.5 [3.0–6.0] | 119,083.4 [88,090.2–150,076.6] | $0.05815 [0.04650–0.06981] |
| 4,096 + edit (original configuration) | 1.5 [1–2] | 7.44% [1.86–13.02] | 0.66% [0.14–1.18] | 0.97% [0.16–1.77] | Not reached | 9.68% [3.42–15.95] | 2.50% [0.00–5.00] | 4.2 [3.4–5.0] | 117,862.5 [116,839.8–118,885.2] | $0.05003 [0.04707–0.05300] |

At 4,096, both standalone runs submitted only the clip with no MEVA boxes. This is
consistent with a finalization-interface penalty, but two repeats do not establish an
effect. Keeping legacy edit and changing only the cap produced the widest range,
including a result above the historical 19.07%. The original configuration itself
did not reproduce 19.07% in either repeat. The data do not establish that a larger cap
caused the regression.

#### Qwen 4B context

Enable `ALIVE_LABELER_PROCEDURE_QWEN_CONTEXT=1` for procedure reviews. It caps keyframes
at `max_pixels = 1280 * 32 * 32 = 1,310,720`. The
[Qwen3-VL README](https://github.com/QwenLM/Qwen3-VL#using-hugging-face-transformers)
uses 1,280 visual tokens as the upper bound in its example budget for a single image;
the spatial compression factor is 32. Resizing happens before model requests, not in
Falcon inputs, and normalized box coordinates still refer to the original frame.
The model keeps eight keyframes and the latest image-bearing `view_frame` or
`view_track` result but sees `[Earlier view image omitted.]` instead of older view
images. Text, compact deltas and turn-budget messages stay in context.

The current A10G endpoint advertises `--max-model-len 32768` and uses
`--gpu-memory-utilization 0.9`. Its vLLM metrics show 3,718 GPU KV blocks of 16 tokens
(59,488 slots). The deployed 4B revision has 36 layers, 8 KV heads and head dimension
128, so BF16 K and V use 147,456 bytes per token. One 65,536-token sequence would need
4,096 blocks (9.00 GiB), versus 8.17 GiB currently allocated. Model weights on disk
are 8.27 GiB, so weights plus the proposed KV cache alone are about 17.27 GiB before
runtime and vision overhead. The current allocation is 378 blocks short: do not
change only `--max-model-len` on this configuration. If a longer context is still
needed, propose a 48 GB L40S with `--max-model-len 65536` and unchanged
`--gpu-memory-utilization 0.9`, and verify its profiled KV capacity after deployment.
No endpoint configuration was changed.

Both five-clip repeats are in `alive_labeler/traces/meva-qwen4b-procedure-context-repeat{1,2}/`.
The 8,192-token cap, standalone tools, turn limit and compact deltas were unchanged.

| 4B procedure configuration | Submitted out of 5 | MEVA recall | Strict mAP@0.5 | Stationary-ignore mAP@0.5 | Precision at 50% recall | IDF1 | Event F1 | Calls / clip | Tokens / clip | Estimated USD / clip |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 + windowed context, two repeats | 0.0 [0–0] | 0.00% [0.00–0.00] | 0.00% [0.00–0.00] | 0.00% [0.00–0.00] | Not reached | 0.00% [0.00–0.00] | 0.00% [0.00–0.00] | 11.0 [11.0–11.0] | 221,561.1 [214,358.4–228,763.8] | $0.04251 [0.03192–0.05310] |

The previous 8K run had four length stops in five clips. The windowed runs had none
in ten clips. Peak prompt size fell from 31,459 to 19,585 tokens in repeat 1 and
27,218 in repeat 2. Nine of ten clips stayed at or below 19,585 tokens, leaving room
for the full output cap. Repeat 2's G339 exceeded the 24,576-token prompt allowance
for that cap but still finished all turns. It had one view image, six invalid track
views and one invalid edit; there were no earlier view images to omit.

All ten clips hit the 12-turn cap. 4B never called `detect` or `submit`, and it
called `set_events` on turn 12 in every clip, after calling `set_scene` on turn 11.
The context change moved the failure from length stops to exhausting the review
budget; it did not improve scored output.

Costs include provider-reported teacher usage and estimated Falcon time at $0.80/hour
for the run's wall time, plus A10G time at $1/hour for the 4B arms. They exclude startup
and idle charges and are not invoice totals.

### Gemini Neon comparison

Raw Gemini 4 Neon matched 122 of 215 MEVA boxes (56.74% recall), compared with
Falcon + ByteTrack's 68 and raw Qwen 4B's 57. With the procedure tools, Gemini
ran the full 24-query Falcon batch on all ten sessions but submitted only three,
two of them on G420, which has no annotated boxes.

| Arm | Submitted out of 5 | MEVA recall | Strict mAP@0.5 | Stationary-ignore mAP@0.5 | Precision at 50% recall | IDF1 | Event F1 | Calls / clip | Tokens / clip | USD / clip |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Falcon + ByteTrack | — | 31.63% | 4.09% | 13.82% | Not reached | 21.16% | 0.00% | 27.0 | 14,665.4 | $0.00250 |
| Strict teacher, 4,096 + edit, historical | 3 | 19.07% | 2.43% | 2.43% | Not reached | 9.06% | 0.00% | 6.6 | 151,579.0 | $0.07029 |
| Strict teacher, 8,192 + edit, two-run mean | 1.5 | 10.93% | 1.11% | 1.42% | Not reached | 6.77% | 0.00% | 4.5 | 119,083.4 | $0.05815 |
| Raw Qwen 4B, 8,192 per frame | — | 26.51% | 2.97% | 2.97% | Not reached | 6.53% | Not scored | 0 tools, 8 requests | 44,906.6 | $0.17041 |
| Gemini procedure, repeat 1 | 2 | 5.12% | 1.19% | 1.19% | Not reached | 8.62% | 7.32% | 4.6 | 118,199.2 | $0.13774 |
| Gemini procedure, repeat 2 | 1 | 0.00% | 0.00% | 0.00% | Not reached | 0.00% | 0.00% | 4.4 | 118,244.0 | $0.12752 |
| Raw Gemini, 8,192 per frame | — | 56.74% | 10.32% | 10.32% | 25.31% | 6.03% | Not scored | 0 tools, 8 requests | 19,855.4 | $0.17601 |

Gemini costs use OpenRouter usage (including upstream BYOK inference where
reported, excluding Falcon compute). The three scored arms cost $2.20638;
including the two rejected integration runs brings recorded run cost to $2.49728,
excluding small smoke requests. Reference rows use the existing provider and GPU
estimates. The teacher 8,192 + edit recall ranged from 0.00% to 21.86%.

The Gemini procedure uses legacy `edit`, a 12-turn limit and an 8,192-token output
cap. OpenRouter rejected requests that ended with the first assistant description:
`Requests ending with a model turn are not supported.` For Gemini only, the
harness follows that description with a user continuation message before it enables
the next step. Gemini requires reasoning, so both arms use `low` effort and do not
apply distillation routing. The traces are comparison only and not training-eligible.

G336, G339 and G421 ended at provider-reported `length` in both repeats, with one
reported output token on each of those turns and 29,549–39,490 input tokens. The
[Pi context clamp](#model-context-limits) set each request's output cap to one.
G329 submitted nine tracks and two events
in repeat 1. In repeat 2, its submit failed because an event actor had no observation
on an evidence frame; the model stopped without a corrected submission.

Raw Gemini returned 482 valid boxes across all 40 frames, with no truncation. It
returned integer `box_2d` in `[ymin,xmin,ymax,xmax]` order on the 0–1000 grid.
The scorer reorders and normalizes the coordinates to `xyxy`. Mean best IoU was
0.46412 versus 0.22798 for raw Qwen 4B. Neither raw arm links boxes across frames.
The raw run reused its completed first clip after the initial cost projection
exceeded the arm's provisional $0.60 limit; the remaining clips ran under a $2.50
projection check.

MEVA boxes cover objects during annotated activities. A real parked car with no
annotation counts as a false positive in strict scoring. Recall uses annotated
boxes as its denominator, so an extra detection leaves recall unchanged on its own.
Recall measures coverage of activity-associated boxes and leaves the quality of
extra detections unknown. Stationary-ignore applies only to linked tracks. Use the
[hand-label set](hand-label-set.md) to measure both moving and static objects.

Scored traces are in `alive_labeler/traces/meva-gemini-neon-procedure-edit8k-cont-r{1,2}/`
and `alive_labeler/traces/meva-gemini-neon-native-frame-8k/`. The procedure example
is `~/halo-trace-share/gemini-neon-procedure.html`.

### Model context limits

Pi's OpenAI adapter calls `clampMaxTokensToContext` in `pi-ai/dist/api/simple-options.js`
before building the request. It estimates input tokens from prior response usage and
new messages, reserves at least 4,096 tokens, and floors the remaining output cap
at one. The adapter puts that cap in `max_tokens` or `max_completion_tokens`. With the
old 32,768-token registration this could happen even below 32K reported input.

Replaying 15 archived one-token `length` turns through the same adapter to a local
HTTP receiver reproduced `max_completion_tokens: 1` in all 15. For example:

| Archived turn | Provider-reported input | Request with old 32,768 context | Request with served context |
| --- | ---: | ---: | ---: |
| Strict teacher 8K + edit, repeat 1, G339 T6 | 28,684 | 1 | 8,192 |
| Gemini 8K + edit, repeat 1, G336 T4 | 39,490 | 1 | 8,192 |
| Qwen 4B 8K, G336 T7 | 31,459 | 1 | 1 |

The harness uses OpenRouter's full advertised `context_length`: 262,144 for
`qwen/qwen3.5-397b-a17b` and 1,048,576 for `google/gemini-4-neon`. The 8,192
output cap is separate. A vLLM model uses the live `max_model_len` from
`/v1/models`. The 4B endpoint last advertised 32,768 and returned HTTP 503 on
this round's checks, so it was not rerun. `--context-window` is available for
other compatible servers that do not report a limit.

`annotationModelRequests` records the final output cap for each turn and whether
the request was blocked, without logging the body or credentials. Pi stops before
sending a request with fewer than 1,024 output tokens and Python reports the turn,
cap and context size. The Qwen image-budget and latest-view options still matter
for its smaller served context.

Both models reran the five clips twice with legacy `edit`, an 8,192-token output
cap and the same 12-turn limit. The teacher used strict routing without fallback.
Gemini used low reasoning effort and remains comparison only. All 117 completion
requests recorded `max_completion_tokens: 8192`; 28 responses reported more than
32,768 input tokens. No turn stopped at `length`.

| Full-context procedure arm | Submitted out of 5 | MEVA recall | Strict mAP@0.5 | Stationary-ignore mAP@0.5 | Precision at 50% recall | IDF1 | Event F1 | Calls / clip | Tokens / clip | USD / clip |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Strict teacher, repeat 1 | 2 | 11.63% | 1.14% | 1.14% | Not reached | 8.83% | 0.00% | 3.2 | 108,202.6 | $0.05395 |
| Strict teacher, repeat 2 | 1 | 11.63% | 1.14% | 1.14% | Not reached | 8.83% | 0.00% | 3.2 | 75,732.4 | $0.03304 |
| Gemini, repeat 1 | 5 | 37.21% | 5.36% | 19.56% | Not reached | 22.15% | 38.78% | 7.2 | 189,062.0 | $0.18410 |
| Gemini, repeat 2 | 5 | 37.21% | 5.36% | 19.56% | Not reached | 21.84% | 34.04% | 7.0 | 187,169.4 | $0.18060 |

Gemini submitted all ten clips, up from three with the 32K registration. Its peak
reported input was 49,035 tokens. The teacher matched the same 25 MEVA boxes in
each repeat, all on G336. Four teacher sessions stopped after returning text
instead of a tool call, two reported model-request errors, and one exhausted the
turn limit. The clamp fix did not address those failures.

Teacher costs include estimated Falcon time. Gemini cost **$1.82350** across both
runs from OpenRouter usage, excluding Falcon compute. These runs are in
`alive_labeler/traces/meva-context-limit-teacher-edit8k-r{1,2}/` and
`alive_labeler/traces/meva-context-limit-gemini-edit8k-r{1,2}/`.

### What Gemini procedure misses

On these five clips, direct Gemini grounding matched 122 of 215 MEVA boxes;
full-context Gemini procedure matched 80 in each repeat. The two modes shared
76 matches: 46 were unique to direct grounding, and four to the procedure.
The procedure used and edited Falcon proposals; a valid submission alone did
not recover the missing matches.

The table applies the existing one-to-one IoU ≥ 0.5 matcher and groups matched
MEVA boxes by height in the original keyframes. All 93 small boxes are on G336:
85 people and eight bikes. The middle bin has eight people and eight vehicles;
all 106 boxes in the large bin are people.

| Reference run | MEVA recall | <40 px | 40 to <100 px | ≥100 px | Strict mAP@0.5 | Stationary-ignore mAP@0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Falcon + ByteTrack | 31.63% | 14/93 | 11/16 | 43/106 | 4.09% | 13.82% |
| Gemini procedure, both full-context repeats | 37.21% | 14/93 | 13/16 | 53/106 | 5.36% | 19.56% |
| Gemini direct, per frame | 56.74% | 16/93 | 15/16 | 91/106 | 10.32% | 10.32% |

Small objects were hard for every arm. Gemini procedure missed 71 small people
and had no same-class candidate with IoU ≥ 0.1 for any of them. On larger people,
43 of its 53 misses had a candidate at IoU 0.1–0.5. The difference between
Gemini procedure and direct grounding is mostly in the large bin, not in the
small objects. None of these three arms matched a bike.

Strict mAP averages AP equally across person, vehicle, and bike. Gemini procedure
scored 14.65%, 1.45%, and 0.00% respectively. Unmatched proposals count against
precision even when MEVA did not label the visible object. Some are errors and
some are unannotated objects; these labels cannot tell us how many are which.
Ignoring unmatched stationary tracks increased the procedure score to 19.56%
without adding any true matches.

### Procedure continuation and box correction

Before a valid submission, a text-only assistant turn triggers a user message:
`Continue the procedure: call the next tool.` The message is in the Pi trace,
and the model request it triggers uses one of the 12 available turns. The host
does not enqueue one after the final turn or after a model error. This includes
the opening description turn. The pilot scores a context-budget-blocked clip
as an unsubmitted clip, logs the error, and continues to the next clip. No
undersized request is sent.

All bake-off repeats used the same five clips, 8,192 configured output tokens,
12 turns and legacy `edit` finishing. The OpenRouter teachers required
distillable routing, with no non-distillable fallback. Qwen3-VL 235B needed
`--omit-reasoning-control`: OpenRouter rejected its image/tool preflight with
that parameter present, and accepted it without relaxing the route policy.
The extra model was NVIDIA Nemotron 3.5 Super VL, an open-weight image and tool
model that passed the same preflight on DeepInfra. GLM Flash and Gemma 4 did not
pass the distillability filter; the screened Kimi and Llama routes did not
accept the strict image/tool request with the configured account.

| Nudge arm | Submitted out of 5 | MEVA recall | <40 px | 40 to <100 px | ≥100 px | Strict mAP@0.5 | Stationary-ignore mAP@0.5 | Precision at 50% recall | IDF1 | Event F1 | Calls / clip | Tokens / clip | Est. USD / clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 397B, R1 | 1 | 11.63% | 14/93 | 7/16 | 4/106 | 2.05% | 2.05% | Not reached | 9.71% | 0.00% | 1.6 | 60,873.4 | $0.02877 |
| Qwen3.5 397B, R2 | 2 | 13.02% | 0/93 | 0/16 | 28/106 | 1.18% | 1.80% | Not reached | 15.95% | 0.00% | 1.8 | 40,560.6 | $0.02057 |
| Qwen3-VL 235B, R1 | 2 | 0.00% | 0/93 | 0/16 | 0/106 | 0.00% | 0.00% | Not reached | 0.00% | 0.00% | 2.8 | 130,278.4 | $0.05387 |
| Qwen3-VL 235B, R2 | 2 | 5.58% | 0/93 | 0/16 | 12/106 | 1.21% | 1.21% | Not reached | 8.51% | 0.00% | 1.8 | 69,470.6 | $0.03200 |
| Qwen3.8 27B, R1 | 5 | 35.81% | 14/93 | 12/16 | 51/106 | 4.08% | 13.97% | Not reached | 20.36% | 0.00% | 6.8 | 228,823.4 | $0.03684 |
| Qwen3.8 27B, R2 | 5 | 36.28% | 14/93 | 12/16 | 52/106 | 4.85% | 15.19% | Not reached | 21.87% | 17.02% | 6.8 | 247,495.4 | $0.03553 |
| Nemotron 3.5 Super VL, R1 | 4 | 0.00% | 0/93 | 0/16 | 0/106 | 0.00% | 0.00% | Not reached | 0.00% | 0.00% | 6.4 | 194,252.0 | $0.01643 |
| Nemotron 3.5 Super VL, R2 | 5 | 4.19% | 0/93 | 0/16 | 9/106 | 0.90% | 0.90% | Not reached | 5.11% | 2.53% | 4.6 | 153,815.0 | $0.01275 |
| Qwen3-VL 4B, R1 | 3 | 5.12% | 0/93 | 0/16 | 11/106 | 0.78% | 0.78% | Not reached | 6.64% | 11.76% | 8.0 | 178,172.0 | $0.02839 |
| Qwen3-VL 4B, R2 | 1 | 0.00% | 0/93 | 0/16 | 0/106 | 0.00% | 0.00% | Not reached | 0.00% | 0.00% | 8.0 | 173,803.4 | $0.03091 |

Qwen3.8 27B led the strict teachers, at 36.05% mean recall and ten valid
submissions. It was the closest to the earlier Gemini procedure at 37.21%.
The 397B arm recorded seven generic model-request failures, so those results
do not isolate the effect of the nudge. The 4B endpoint was already running
and advertised 32,768 tokens. It used the windowed image context; four of the
ten scored sessions ran out of output room and the host blocked those requests.
The bake-off traces are under `alive_labeler/traces/meva-nudge-*/`. The initial
4B attempt stopped at the first budget block and is separate from the two
`meva-nudge-qwen4b-scored-r{1,2}` repeats.
The scored runs recorded $0.59110 in OpenRouter usage and about $0.89 in
estimated GPU time, before preflights, the initial 4B attempt, and idle time.

#### Optional box correction and tiled detection

For the correction experiment, set `ALIVE_LABELER_PROCEDURE_NATIVE_BOX_FORMAT`
to `qwen` for `bbox_2d` in XYXY order, or `gemini` for `box_2d` in YXYX order.
Both use integers on a 0–1000 grid. `fix_box` corrects an observation in place
without changing its ID or track; `add` creates a new observation. Drafts and
tool results still use normalized XYXY. Existing normalized edits remain accepted.

With this option enabled, `detect` also accepts `tile: true` for a focused
batch. Falcon sees four native-resolution crops with approximately 15% overlap
along each axis. The host remaps boxes to the full frame, suppresses duplicated
crop proposals at IoU ≥ 0.5, and skips proposals that overlap an accepted
same-class observation at that threshold. The prompt still asks for a full-frame
first batch. Falcon calls within each batch remain serial.

| Correction arm | Submitted out of 5 | MEVA recall | <40 px | 40 to <100 px | ≥100 px | Strict mAP@0.5 | Stationary-ignore mAP@0.5 | Precision at 50% recall | IDF1 | Event F1 | Calls / clip | Tokens / clip | USD / clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Gemini, R1 | 4 | 33.49% | 15/93 | 13/16 | 44/106 | 4.34% | 18.43% | Not reached | 19.56% | 34.04% | 7.8 | 219,366.4 | $0.22935 |
| Strict Qwen3.8 27B, R1 | 5 | 36.28% | 14/93 | 12/16 | 52/106 | 3.45% | 9.04% | Not reached | 18.60% | 0.00% | 7.8 | 312,614.8 | $0.04132 |
| Strict Qwen3.8 27B, R2 | 5 | 36.28% | 14/93 | 12/16 | 52/106 | 4.83% | 15.16% | Not reached | 21.84% | 0.00% | 6.4 | 235,453.4 | $0.03990 |

Gemini made two in-place corrections and 43 native-coordinate adds. One
correction had a same-class MEVA box at IoU ≥ 0.5 before or after the edit:
G329, keyframe 1, observation 3 improved from **0.5155 to 0.7611** against
the same MEVA annotation. The other did not reach 0.5 on either side. Among
eligible corrections, one improved and none worsened. G329 did not submit
because an event actor lacked an observation on an evidence frame.

Qwen3.8 made 30 native adds in R1 and six in R2, but no `fix_box` calls.
It used the tiled batch once, on G420 in R1, which has no MEVA boxes. That
does not test whether tiling helps on the small objects in G336. The three
runs found no bikes. More corrections on annotated frames are needed before
comparing models on this operation.

The runs are under `alive_labeler/traces/meva-tiled-*/`. They cost $1.33304
in OpenRouter usage plus about $0.34 in estimated GPU time. Gemini remains
comparison only; its per-clip cost is OpenRouter usage. The teacher's
per-clip cost also includes estimated Falcon time.

#### Fixed-draft correction and G336 tiling

The correction test gives both models the same Falcon + ByteTrack draft from
`live-meva-serial-falcon`. It sends a numbered overlay and box list in one
request per annotated keyframe, for 32 requests per model. G420 has no
annotated keyframes and stays unchanged. The only edits are native-coordinate
`fix_box`, `add`, and `reject`; there are no scene, event, or submission calls.
For each fix, compare both versions against the same-class truth box with the
highest IoU on either side, provided that IoU reaches 0.5. Save each pair and its
outcome in `metrics.json`. The Gemini responses are comparison only.

| Fixed-draft arm | MEVA recall | <40 px | 40 to <100 px | ≥100 px |
| --- | ---: | ---: | ---: | ---: |
| Falcon + ByteTrack, before edits | 31.63% | 14/93 | 11/16 | 43/106 |
| Strict Qwen3.8 27B, after edits | 27.91% | 11/93 | 12/16 | 37/106 |
| Gemini Neon, after edits | 43.72% | 14/93 | 14/16 | 66/106 |

| Model | Fix / add / reject | Improved | Worsened | Unchanged | Unmatched | Mean IoU, before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict Qwen3.8 27B | 327 / 29 / 2 | 21 | 43 | 0 | 263 | 0.6689 → 0.5638 |
| Gemini Neon | 27 / 76 / 11 | 12 | 2 | 0 | 13 | 0.4172 → 0.8294 |

Gemini gained 26 matches, including 23 more large people. Qwen lost eight
matches overall. On G329 keyframe 3, observation 4 fell from 0.8192 to 0.0149
under Qwen; Gemini also worsened the same box, but retained a match at 0.5936.
On G421 keyframe 4, Gemini moved observation 50 from 0.2645 to 0.9430.
The models edited different subsets, so the IoU means are not a paired model
comparison. One Qwen response was rejected atomically because a fix lacked
an observation ID. Gemini returned valid edits for all 32 keyframes.

The scored replay directories are `alive_labeler/traces/meva-fixed-correction-qwen-replay/`
and `alive_labeler/traces/meva-fixed-correction-gemini-replay/`. Each
`metrics.json` includes the per-fix IoUs; the original provider responses are
in the corresponding `-scored` directories. Replay strips an outer JSON
fence without issuing another request. The 64 calls cost $0.80235, including
Gemini's upstream BYOK charges; tiling added about $0.02 in modeled GPU time.

#### Native-resolution Falcon and targeted zoom

The pilot keyframes are 1920 × 1080 (G336 and G339) or 1920 × 1072 (G329,
G421 and G420). Falcon-only pilot runs finish detection and ByteTrack before
fixed-draft correction starts. In procedure mode the VLM sees the keyframes
first, then calls `detect` to populate the draft.

Use `--falcon-native` to keep Falcon's full-frame input at source resolution
instead of the default 512 px long edge. The Falcon-only pilot sends one
request at a time.

```bash
python -m alive_labeler.pilot --arm falcon --data "$HOME/halo-meva-pilot/clips.json" \
  --falcon-url "$FALCON_URL" --falcon-native --output alive_labeler/traces/native-falcon
python -m alive_labeler.correction --data "$HOME/halo-meva-pilot/clips.json" \
  --baseline alive_labeler/traces/native-falcon --format gemini --router-budget 1.5 \
  --zoom-falcon-url "$FALCON_URL" --output alive_labeler/traces/native-gemini-zoom
```

Omit `--zoom-falcon-url` for a single correction request per frame. Use
`--format qwen` for strict Qwen3.8 27B. With zoom enabled, correction allows
up to two crop requests before the final edit array. Procedure mode offers
the same tool within its regular turn budget when
`ALIVE_LABELER_PROCEDURE_NATIVE_BOX_FORMAT` is set to `qwen` or `gemini`.
Zoom takes a frame and a
full-frame region on the model's native 0–1000 grid. Falcon runs on the
unscaled crop for each supplied class prompt, or for all configured classes
if prompts are omitted. The host maps boxes back to the full frame, adds
only proposals without a same-class accepted box at IoU ≥ 0.5, and returns
the numbered crop. Existing IDs and tracks stay unchanged; the correction
runner does not rerun ByteTrack on the edited draft.

| Falcon input | Stage | MEVA recall | <40 px | 40 to <100 px | ≥100 px |
| --- | --- | ---: | ---: | ---: | ---: |
| 512 px | Before ByteTrack | 36.74% (79/215) | 14/93 | 12/16 | 53/106 |
| 512 px | After ByteTrack | 31.63% (68/215) | 14/93 | 11/16 | 43/106 |
| Native | Before ByteTrack | 30.23% (65/215) | 0/93 | 0/16 | 65/106 |
| Native | After ByteTrack | 26.98% (58/215) | 0/93 | 0/16 | 58/106 |

Both proposal rows apply the same 0.5 score cutoff used at ByteTrack input.
Native Falcon completed 120 serial detections on the existing L4 without
an endpoint configuration change. The five-clip run took 217.55 seconds
including tracking, versus 56.09 seconds for the 512 px run. Full-frame
native upload improved large-object recall but lost every small and medium
match on this pilot. The native draft is in
`alive_labeler/traces/meva-native-falcon-scored/`. The server resized
these uploads before inference; see the G336 resolution audit below.

| Native-draft correction | MEVA recall | <40 px | 40 to <100 px | ≥100 px | Improved / worsened fixes | Mean eligible IoU, before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemini Neon, no zoom | 46.98% (101/215) | 12/93 | 12/16 | 77/106 | 8 / 0 | 0.5475 → 0.7500 |
| Gemini Neon, zoom | 47.44% (102/215) | 12/93 | 12/16 | 78/106 | 12 / 0 | 0.6218 → 0.7233 |
| Strict Qwen3.8 27B, no zoom | 33.49% (72/215) | 3/93 | 7/16 | 62/106 | 22 / 30 | 0.6772 → 0.6256 |
| Strict Qwen3.8 27B, zoom | 30.23% (65/215) | 2/93 | 5/16 | 58/106 | 1 / 4 | 0.5347 → 0.4008 |

All arms started from the same 58-match native draft. Correction recall
includes crop proposals and model edits, not another tracking pass. Gemini
used zoom 13 times (25 Falcon requests); Qwen used it nine times (12 Falcon
requests). Qwen's zoom run had 19 invalid final responses, compared with none
without zoom, so the result does not isolate Falcon crop quality. Gemini
gained one large-object match with zoom and no small-object matches.

The Gemini arms are comparison only. The no-zoom run cost $1.24318, plus
$0.08770 for an initial attempt stopped by the projected-spend guard. Gemini
with zoom cost $1.56510. Both Qwen arms together cost $0.10463. These charges
include BYOK inference and exclude Falcon compute. The Falcon endpoint was
paused after the experiments.

#### Inspect missed annotations

To inspect the Gemini misses, run the gallery on the scored replay. The HTML
shows crop examples and full-frame overlays; the adjacent JSON lists all
unmatched annotations and their candidate boxes.

```bash
python -m alive_labeler.miss_gallery --data "$HOME/halo-meva-pilot/clips.json" \
  --predictions alive_labeler/traces/meva-fixed-correction-gemini-replay/predictions.json \
  --baseline alive_labeler/traces/live-meva-serial-falcon \
  --output "$HOME/halo-trace-share/gemini-misses.html"
```

On submission, the host drops an event if its evidence falls outside its
time span or an actor has no accepted track observation on an evidence
frame. The tool result, trace snapshot, and labels record each dropped event
and its reason. `validate` previews the drops without changing the draft.
Other validation errors still prevent submission.

G336 tiling used `person` and `bicycle` on all eight keyframes, with full-frame
512 px thumbnails as the untiled control. Native tiled detection improved
small-box recall **before tracking**, from **14/93 (15.05%)** to **18/93
(19.35%)**. After the same score cutoff of 0.5 and ByteTrack, recall fell from
**14/93 (15.05%)** to **9/93 (9.68%)**. Neither arm matched any of the eight
bikes. The 16 untiled calls took 8.29 s in total (0.48 s median); the 64 tile
calls took 75.42 s (1.07 s median). Full local wall time, including crop and
tracking work, was 8.66 s versus 87.61 s. Runs were serial.

#### G336 Falcon resolution audit

`--falcon-native` uploads 1920 × 1080. The JSON prediction route
passes its request-level size limit to the Falcon worker's resize function.
The L4 launch sets the server default to 1024 px for the multipart route;
the JSON schema separately defaults to **1536 px**, which the pilot leaves
unset.

On the first G336 frame the JSON default and explicit 1536 both used
5,200 input tokens, consistent with **1536 × 864**. Explicit 1024 used 2,320
tokens, consistent with **1024 × 576**. Each response reported 1920 × 1080
because those fields describe the uploaded image, not the inference grid.

The model uses 16 × 16 patches. The deployment has 256 KV pages, max batch
size 4, and 8,192-token sequence and prefill limits. The high-resolution
feature cache was reduced from 100 entries to 8; it stores image features,
not detections.

The archived full-frame pilot capped generation at 128 tokens; every G336
person request returned 42 boxes, none matching at IoU ≥ 0.5. There is no
fixed box cap in the response builder: the first-frame default-size probe
with an 8,192-token request cap returned 605 boxes (2,992 output tokens),
still with no person match on that frame. That single-frame probe does not
establish why full-frame recall was poor across the clip.

The 3 × 3 person-only test used all eight G336 keyframes and 768 × 432
overlapping crops (25% of the crop on each axis; no pixel resize).
The tiles are 48 × 27 patches, and all 72 responses used 1,312 input tokens
(1,296 patches plus 16 other tokens). Matching uses the harness's one-to-one
IoU ≥ 0.5 rule; small means annotated height under 40 px.

| G336 person proposals, before ByteTrack | Boxes | Small people | All people |
| --- | ---: | ---: | ---: |
| 512 px full frame, earlier tiling control | 92 | 14/85 | 25/101 |
| Native upload full frame, earlier pilot | 336 | 0/85 | 0/101 |
| Earlier 2 × 2 tiles, after tile NMS | 121 | 18/85 | 32/101 |
| Native 3 × 3 tiles, all boxes | 165 | 24/85 | 37/101 |
| Native 3 × 3 tiles, score ≥ 0.5 | 165 | 24/85 | 37/101 |
| Native 3 × 3 tiles, after NMS, either cutoff | 141 | 24/85 | 37/101 |

The live response schema exposes no box score. As in the pilot, missing
scores count as 1.0, so the cutoff removed none. Tile requests took 52.91 s
in total (0.71 s median); the modeled cost including startup and probes was
under $0.08 at $0.80 per L4-hour. No image limit or hardware change was made.
The endpoint was paused after the run.

With the endpoint resumed and `ALIVE_LABELER_FALCON_API_KEY` set, collect
and score the tiles, then pause the endpoint. Omit `--falcon-url` to
rescore the saved responses without calling Falcon.

```bash
python -m alive_labeler.falcon_grid --data "$HOME/halo-meva-pilot/clips.json" \
  --falcon-url "$FALCON_URL" --tiles "$HOME/halo-falcon-grid-tiles.jsonl" \
  --probes "$HOME/halo-falcon-grid-full-frame.jsonl"
```

#### Five-clip native detector sweep

The sweep scores person, vehicle, and bike proposals on the same 40
keyframes without ByteTrack. The 215 MEVA observations include 93 under
40 px tall: 3 under 10 px, 13 from 10 to under 20 px, and 77 from 20 to under
40 px. All 93 are on G336, including 85 people and 8 bikes.

For each square grid, adjacent crops overlap by about 15%. Bounds align
crop dimensions to 16 pixels so Falcon can use the source pixels without
resizing. YOLO, RT-DETR, and Qwen pad native inputs to multiples of 32
without scaling the image. Boxes map back to the source frame before
same-class cross-tile suppression at IoU 0.5. With confidence scores, the
higher-scored box wins; otherwise the farther box from an interior crop
edge wins. MEVA matching uses one-to-one, same-class IoU ≥ 0.5.

- Falcon uses three serial calls per crop, one per class prompt, with a
  768-output-token cap. The 1 × 1 arm is unavailable on this deployment:
  1920 px exceeds the 1536 px JSON default, and even if the request used
  a higher limit, the 8,192-token sequence would not leave room for 768 output
  tokens after native image patches. No deployment limit was changed.
- Base Qwen3-VL-4B uses streamed JSON grounding with an 8,192-token cap
  and retries truncated replies at 12,288. The first four native
  full-frame replies were still invalid at 12,288 with default sampling.
  A repetition penalty of 1.16 produced valid JSON on the first frame
  in a smoke test, so the scored sweep used that setting on
  all grids. A live probe matched the padded image-token counts for both
  source heights at every grid size.
- The conventional detectors use public COCO weights: Ultralytics YOLO11s
  (AGPL-3.0, benchmark only) and PekingU RT-DETRv2-R18
  (Apache-2.0). Both run at native size and with their default 640 px
  preprocessing as a reference. Scores down to 0.01 are kept; the
  0.25 rows rescore the same proposals. mAP50 uses ranked real confidence
  scores. No Alive internal weights are used.

RT-DETRv2-R18 with 4 × 4 crops and its default resize found **179/215**
annotations at the 0.01 cutoff, including **60/85** small people on G336.
It returned 34,027 proposals and reached 16.0% mAP50. At 0.25 it found
154/215 annotations and 45/85 small people from 1,741 proposals, with
15.4% mAP50. The best native RT-DETR grid was 2 × 2 (157/215 at 0.01);
using smaller native crops did not reproduce the gains from resizing.
YOLO11s did best overall with a native full frame at 0.01 (147/215).

Base Qwen3-VL-4B peaked at 4 × 4 (122/215), but still missed 65 of
85 small G336 people. Falcon also peaked at 4 × 4 (125/215, with 32/85
small G336 people). Neither arm supplies confidence scores for ranked mAP50.

| Falcon grid | All /215 | <40 /93 | 40–<100 /16 | ≥100 /106 | <10 /3 | 10–<20 /13 | 20–<40 /77 | G336 people /85 | Boxes | Calls | At token cap | Crop seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 1 | Unavailable | — | — | — | — | — | — | — | — | — | — | — |
| 2 × 2 | 114 | 24 | 13 | 77 | 0 | 3 | 21 | 24 | 2,141 | 480 | 6 | 524 |
| 3 × 3 | 116 | 25 | 14 | 77 | 0 | 3 | 22 | 25 | 1,065 | 1,080 | 1 | 726 |
| 4 × 4 | 125 | 32 | 14 | 79 | 0 | 3 | 29 | 32 | 2,752 | 1,920 | 7 | 1,098 |
| 5 × 5 | 75 | 27 | 12 | 36 | 0 | 3 | 24 | 27 | 4,574 | 3,000 | 13 | 1,531 |

Falcon returned valid responses, but 27 of 6,480 requests reached the
raised cap. Three follow-up calls at 4,096 tokens still reached the cap
and took about 60 seconds per crop. The table uses the original 768-token
run throughout; the sweep does not establish what an uncapped run would recover.

| Qwen3-VL-4B grid | All /215 | <40 /93 | 40–<100 /16 | ≥100 /106 | <10 /3 | 10–<20 /13 | 20–<40 /77 | G336 people /85 | Boxes | Calls | Truncated / invalid | Crop seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 1 | 103 | 12 | 10 | 81 | 0 | 0 | 12 | 12 | 294 | 40 | 0 / 0 | 353 |
| 2 × 2 | 114 | 9 | 14 | 91 | 0 | 0 | 9 | 9 | 431 | 161 | 1 / 1 | 961 |
| 3 × 3 | 114 | 19 | 14 | 81 | 0 | 0 | 19 | 19 | 572 | 361 | 0 / 7 | 903 |
| 4 × 4 | 122 | 20 | 13 | 89 | 0 | 0 | 20 | 20 | 638 | 640 | 0 / 5 | 953 |
| 5 × 5 | 76 | 16 | 11 | 49 | 0 | 0 | 16 | 16 | 850 | 1,001 | 0 / 2 | 1,373 |

The truncated column counts replies still truncated after retry. Crop
seconds sum per-crop elapsed time; Qwen requests overlap.
Estimated endpoint compute was about $1.91, including startup, the discarded
Qwen attempt, and the Falcon cap probe, at $0.80 per L4-hour and $1 per A10G-hour. Both endpoints
were paused after the sweep. The conventional detectors ran on CPU.

Counts below are matches before tracking. Each pair is at confidence
0.01 / 0.25. The small sub-bands use box height in the source frame.

| Detector / input | Grid | All /215 | <40 /93 | 40–<100 /16 | ≥100 /106 | <10 /3 | 10–<20 /13 | 20–<40 /77 | G336 people /85 | mAP50 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s native | 1 × 1 | 147 / 110 | 37 / 18 | 14 / 10 | 96 / 82 | 0 / 0 | 1 / 0 | 36 / 18 | 37 / 18 | 13.1 / 11.0 |
| YOLO11s native | 2 × 2 | 144 / 111 | 34 / 17 | 14 / 12 | 96 / 82 | 0 / 0 | 0 / 0 | 34 / 17 | 34 / 17 | 12.5 / 10.9 |
| YOLO11s native | 3 × 3 | 146 / 119 | 38 / 19 | 14 / 13 | 94 / 87 | 0 / 0 | 1 / 0 | 37 / 19 | 38 / 19 | 9.7 / 8.7 |
| YOLO11s native | 4 × 4 | 133 / 112 | 31 / 18 | 13 / 12 | 89 / 82 | 0 / 0 | 0 / 0 | 31 / 18 | 31 / 18 | 9.9 / 9.2 |
| YOLO11s native | 5 × 5 | 106 / 78 | 36 / 17 | 13 / 13 | 57 / 48 | 0 / 0 | 1 / 0 | 35 / 17 | 36 / 17 | 4.0 / 3.5 |
| YOLO11s default | 1 × 1 | 124 / 92 | 14 / 4 | 14 / 11 | 96 / 77 | 0 / 0 | 0 / 0 | 14 / 4 | 14 / 4 | 13.2 / 11.5 |
| YOLO11s default | 2 × 2 | 137 / 115 | 28 / 16 | 14 / 13 | 95 / 86 | 0 / 0 | 1 / 0 | 27 / 16 | 28 / 16 | 12.5 / 11.5 |
| YOLO11s default | 3 × 3 | 143 / 120 | 32 / 17 | 14 / 14 | 97 / 89 | 0 / 0 | 1 / 0 | 31 / 17 | 32 / 17 | 9.5 / 8.5 |
| YOLO11s default | 4 × 4 | 136 / 114 | 31 / 17 | 14 / 11 | 91 / 86 | 0 / 0 | 2 / 0 | 29 / 17 | 31 / 17 | 11.4 / 10.6 |
| YOLO11s default | 5 × 5 | 97 / 74 | 32 / 20 | 14 / 12 | 51 / 42 | 0 / 0 | 2 / 1 | 30 / 19 | 32 / 20 | 3.7 / 3.3 |
| RT-DETRv2-R18 native | 1 × 1 | 113 / 72 | 32 / 17 | 16 / 14 | 65 / 41 | 0 / 0 | 0 / 0 | 32 / 17 | 32 / 17 | 5.3 / 4.5 |
| RT-DETRv2-R18 native | 2 × 2 | 157 / 141 | 45 / 36 | 15 / 14 | 97 / 91 | 1 / 0 | 5 / 1 | 39 / 35 | 44 / 36 | 15.7 / 15.4 |
| RT-DETRv2-R18 native | 3 × 3 | 152 / 130 | 43 / 31 | 15 / 14 | 94 / 85 | 1 / 0 | 6 / 3 | 36 / 28 | 41 / 31 | 8.4 / 8.0 |
| RT-DETRv2-R18 native | 4 × 4 | 112 / 94 | 43 / 32 | 13 / 9 | 56 / 53 | 1 / 0 | 8 / 3 | 34 / 29 | 41 / 32 | 6.0 / 5.8 |
| RT-DETRv2-R18 native | 5 × 5 | 52 / 37 | 30 / 22 | 4 / 3 | 18 / 12 | 1 / 0 | 1 / 1 | 28 / 21 | 29 / 22 | 1.1 / 1.0 |
| RT-DETRv2-R18 default | 1 × 1 | 139 / 126 | 29 / 21 | 15 / 14 | 95 / 91 | 0 / 0 | 2 / 1 | 27 / 20 | 29 / 21 | 13.3 / 12.8 |
| RT-DETRv2-R18 default | 2 × 2 | 159 / 133 | 45 / 30 | 15 / 15 | 99 / 88 | 0 / 0 | 6 / 3 | 39 / 27 | 45 / 30 | 13.2 / 12.5 |
| RT-DETRv2-R18 default | 3 × 3 | 169 / 145 | 51 / 36 | 16 / 14 | 102 / 95 | 1 / 0 | 8 / 4 | 42 / 32 | 49 / 36 | 14.0 / 13.4 |
| RT-DETRv2-R18 default | 4 × 4 | 179 / 154 | 62 / 46 | 16 / 15 | 101 / 93 | 1 / 1 | 9 / 5 | 52 / 40 | 60 / 45 | 16.0 / 15.4 |
| RT-DETRv2-R18 default | 5 × 5 | 142 / 112 | 62 / 43 | 15 / 15 | 65 / 54 | 0 / 0 | 9 / 8 | 53 / 35 | 61 / 43 | 5.7 / 5.5 |

The local detector arms need `ultralytics==8.3.222` and
`transformers==4.57.1` in addition to the harness dependencies. Use
`yolo-native`, `yolo-default`, `rtdetr-native`, or `rtdetr-default`
in the command below. For `falcon` and `qwen4b`, use the running
endpoint, set `SWEEP_ENDPOINT` (Falcon ends in `/v1/predictions`; Qwen
ends in `/v1`) and `SWEEP_API_KEY`, and pause the endpoint when done.
The collector flushes a JSONL record per crop. Use `--score-only` to
read it without inference; the output omits incomplete grids.

```bash
python -m alive_labeler.tile_sweep yolo-native --data "$HOME/halo-meva-pilot/clips.json" \
  --log "$HOME/halo-sweep-yolo11s-native.jsonl" --weights "$HOME/halo-yolo11s.pt"
```

#### RT-DETR and Falcon review

`detect_coco` starts the draft with public RT-DETRv2-R18 (Apache-2.0)
on 4 × 4 crops, resized to the model's default 640 × 640. It takes COCO
names and all keyframe indices. The MEVA pilot maps those names to
person, vehicle, and bike before confidence-ranked cross-tile NMS.
The detector keeps scores down to 0.01. Boxes at or above 0.25 enter
the overlay and tracking; lower-scoring candidates remain in the raw
draft and only enter the submission if the reviewer accepts them.
Tracking groups accepted boxes without discarding unlinked observations.

The reviewer reads `coco_classes.json` or `draft_boxes.json` through
`read_file`. These virtual JSON files are a fixed allowlist, not paths
on the host. Draft reads take one frame or track and return up to 100
rows with a continuation offset; set `candidates: true` for the
low-confidence pool. Pi's built-in tools remain disabled.
The reviewer uses `edit` to reject, fix, or add boxes, then calls
`detect_falcon` only for a specific miss. For a focused native crop it
passes the same 0–1000 coordinate order as its box edits. Crops larger
than Falcon's 1536 px limit are rejected. The reviewer finishes with
scene, events, and submission.

The runner reports plain RT-DETR at both cutoffs, the tracked draft
before review, the state before the first Falcon call (or the final
review state if Falcon was not called), and the final box state.
Non-submitted drafts are still scored and reported separately from
submission success. Rejects are judged against one-to-one MEVA matches
immediately before each edit. Fixes compare both boxes with the same
annotation at IoU ≥ 0.5 either before or after. Reported mAP ranks
RT-DETR boxes by confidence; manual and unscored Falcon additions get
a fixed nominal score of 0.25. MEVA does not label every visible object,
so unmatched predictions and rejects are not definitive errors or successes.

```bash
ALIVE_LABELER_PROCEDURE_QWEN_CONTEXT=1 ALIVE_LABELER_PROCEDURE_FINISH=edit \
  ALIVE_LABELER_MAX_TURNS=14 python -m alive_labeler.detector_review \
  --data "$HOME/halo-meva-pilot/clips.json" --output "$HOME/halo-two-detector-results" \
  --falcon-url "$FALCON_URL" --qwen-url "$QWEN_URL" --router-budget 5
```

Use the same Falcon and Qwen endpoints as the earlier sweep. The command
expects `HF_TOKEN_HALO` and `INTEL_OPENROUTER_API_KEY`; it does not manage
endpoint lifecycle. Pause both endpoints when finished. Teacher calls are
strict; Gemini is comparison-only.

On the five-clip pilot, ByteTrack linked the starting boxes without
changing detection recall. Review improved precision but did not
recover the low-confidence baseline's recall.

| Draft | MEVA /215 | <40 px /93 | 40–<100 px /16 | ≥100 px /106 | Boxes | Precision | mAP@0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain RT-DETR, 0.01 | 179 | 62 | 16 | 101 | 33,330 | 0.54% | 16.05% |
| Plain RT-DETR, 0.25 / tracked before review | 154 | 46 | 15 | 93 | 1,738 | 8.86% | 15.42% |
| Strict Qwen3.8-27B after review | 154 | 46 | 15 | 93 | 1,601 | 9.62% | 15.79% |
| Base Qwen3-VL-4B after review | 152 | 46 | 15 | 91 | 1,692 | 8.98% | 15.57% |
| Gemini Neon after review | 147 | 43 | 14 | 90 | 1,035 | 14.20% | 16.00% |

These are observation scores. The runner's IDF1 uses one ID per
observation and does not measure track continuity. No model called
Falcon, so the after-review and final box scores are identical and
this run does not measure Falcon's value as a second pass.

| Reviewer | Valid submissions /5 | Correct / wrong rejects | Improved / worsened / unmatched fixes | Mean eligible IoU |
| --- | ---: | ---: | ---: | ---: |
| Strict Qwen3.8-27B | 4 | 136 / 1 | 0 / 0 / 0 | — |
| Base Qwen3-VL-4B | 0 | 44 / 2 | 0 / 0 / 0 | — |
| Gemini Neon | 5 | 693 / 11 | 5 / 1 / 3 | 0.640 → 0.724 |

The 4B scores are from unfinished drafts. Two requests hit the
client-side output budget guard for the 32,768-token endpoint, and
another reply ended at the endpoint's context limit. Both endpoints
finished paused. Review cost $1.522 in reported router usage and an
estimated $0.562 for the L4 and A10G, using 1,124 s of launcher wall
time for each endpoint. The baseline box counts are from this run,
not the earlier sweep, which used a slightly different input set of boxes.

#### Gemma 4 26B-A4B grounder

The raw arm uses `google/gemma-4-26b-a4b-it` through OpenRouter,
pinned to Google without provider fallback. Strict routing returned
HTTP 404 because no available endpoint allowed text distillation, so
this is a comparison arm, not a teacher trace. The one-image test found
the synthetic red square at IoU 0.980, using Gemma's y-first integer
`box_2d` coordinates on a 0–1000 grid. No dedicated endpoint was needed.

| Grid | MEVA /215 | <40 px /93 | 40–<100 px /16 | ≥100 px /106 | G336 small people /85 | Boxes | Invalid / calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 1 | 92 | 2 | 12 | 78 | 2 | 285 | 8 / 40 |
| 4 × 4 | 104 | 7 | 15 | 82 | 7 | 597 | 446 / 640 |

Neither grid produced a truncated response. In three sampled invalid
4 × 4 cases, Gemma returned a prose no-detections message instead of
the required JSON array. All invalid replies are counted, including
such no-detections messages. Base Qwen3-VL-4B matched 103/215 at 1 × 1
and 122/215 at 4 × 4, with 12 and 20 G336 small-person matches,
respectively. Gemma's summed request time was 233 and 1,049 seconds
with four overlapping requests. At Google catalog rates the run cost
an estimated $0.069.

```bash
SWEEP_ENDPOINT=https://openrouter.ai/api/v1 SWEEP_API_KEY="$INTEL_OPENROUTER_API_KEY" \
  python -m alive_labeler.tile_sweep gemma --data "$HOME/halo-meva-pilot/clips.json" \
  --grids 1 4 --log "$HOME/halo-sweep-gemma26b.jsonl" --router-budget 2
```

Halo documents this exact 26B-A4B model for `ft-gemma` in its
[Gemma 4 MoE cookbook](../../human-docs/cookbooks/halo-gemma4-moe-cookbook.md).
The supplied EP8 SFT recipe trains on text, not video keyframes. Image
SFT would need aligned conversations and images, the native multimodal
processor and unpacked batches, plus a training smoke test. The
checkpoint's trainability is separate from whether the hosted output
can be distilled.

#### Fixed-call track and activity pilot

This zero-shot pilot tests the image format before creating any SFT
rows. It reads the prior review runner's `plain_0.01` output (RT-DETRv2
4 × 4 crops with 640 × 640 preprocessing and cross-tile NMS) and runs
ByteTrack. It reviews at most eight tracks per clip, ranked by number
of observations and then mean detector score. Predictions outside
that cap are excluded from both the before- and after-review scores;
the uncapped ByteTrack baseline is reported separately.

Each review request has two images: the full keyframe with the largest
box highlighted, and a contact sheet of the track's crops with frame
numbers. The model keeps or rejects the track, or fixes one box using
full-frame integer XYXY coordinates on a 0–1000 grid. An invalid review
leaves the box score unchanged, but only explicitly kept or fixed
tracks appear in the next request. That activity request shows a grid
of actor rows and frame columns plus a full context frame. The answer
contains only the 37 MEVA activity types, displayed actor IDs, and
inclusive start/end keyframes.

Recall size bands use MEVA box heights; precision bands use predicted
heights. A rejected track counts as MEVA-matched if any of its
observations matched before review. Activity F1 reuses the evaluator's
type-by-keyframe score on annotated keyframes. A second F1 also
requires the full actor set. It maps kept tracks one-to-one to MEVA
tracks by descending counts of matched observations; an unmapped
actor cannot match a ground-truth actor.

```bash
python -m alive_labeler.track_activity \
  --data "$HOME/halo-meva-pilot/clips.json" \
  --detector-results "$HOME/halo-two-detector-results/teacher" \
  --output "$HOME/halo-trace-share/track-activity" --qwen-url "$QWEN_URL"
```

`QWEN_URL` is the existing 4B endpoint's OpenAI-compatible base URL,
including `/v1`. The 27B teacher uses strict distillable routing;
Gemini is comparison-only. The output includes the exact image pairs,
model replies, and `index.html`. No training rows are generated.

On the five pilot clips, the cap selected 36 tracks: eight each on
G336, G339, G329, and G421, and four on G420. Uncapped ByteTrack matched
115 of 215 boxes at 10.43% precision. The selected tracks matched 47
of 215 at 19.42% precision before review. All three reviewers retained
47 matches: 0/93 under 40 px, 0/16 at 40–<100 px, and 47/106 at
100 px or taller. The cap removed all starting matches below 100 px,
so this run does not measure review quality on matched small objects.

| Reviewer | Box precision after | Rejected matched / unmatched | Fixes improved / unmatched | Mean matched fix IoU before → after | Activity F1 | Exact-actor activity F1 |
|---|---:|---:|---:|---:|---:|---:|
| Base Qwen3-VL-4B | 24.87% | 0 / 10 | 0 / 6 | — | 0.00% | 0.00% |
| Strict Qwen3.8-27B | 23.74% | 0 / 8 | 1 / 2 | 0.068 → 0.607 | 35.42% | 0.00% |
| Gemini Neon (comparison only) | 22.82% | 0 / 7 | 2 / 8 | 0.174 → 0.716 | 47.06% | 23.88% |

Each model made 41 calls with no request errors or syntactically
invalid JSON. Four of the five 4B activity replies failed schema
validation: two used end index 8 rather than 7, and two used activity
IDs outside the allowed list. The other activity reply was an empty
list. No activity or review replies failed validation on the other models.

| Reviewer | Prompt tokens | Completion tokens | Invalid replies | Cost |
|---|---:|---:|---:|---:|
| Base Qwen3-VL-4B | 54,271 | 810 | 4/41 | ≤ $0.136, estimated |
| Strict Qwen3.8-27B | 54,831 | 617 | 0/41 | $0.00547 |
| Gemini Neon (comparison only) | 96,618 | 11,393 | 0/41 | $0.46075 |

The 4B estimate uses the whole 487-second launcher wall time at
$1 per A10G-hour, including startup and idle time while the routed
calls ran. The endpoint finished paused. Total estimated and reported
cost was at most $0.602.

#### Fifty-row review and activity trial

The frame-and-contact-sheet run had no frame-only control, so it does
not isolate the effect of the contact sheet. It improved precision
without increasing MEVA recall. This trial builds 50 SFT rows total
and measures what correct review decisions could recover before
training a model.

The original trial took every fifteenth source from the staged list, for ten
MEVA KF1 clips disjoint from the five pilot clips and the 20 hand-label
clips. It runs RT-DETRv2 on the same 4 × 4 upscaled tiles at 0.01 and
uses ByteTrack without the eight-track cap. ByteTrack groups proposals
but does not filter them: any proposal it does not associate becomes
a single-box track. Rows sample across box heights and clips.

- **Keep:** At least 75% of a track's frames match its MEVA track at
  IoU ≥ 0.5, and no frame with a mapped annotation falls below 0.5.
- **Fix:** Otherwise, a track with a MEVA anchor gets the coordinates
  for its worst correctable frame on the integer 0–1000 grid. Tracks
  with no usable correction stay out of the training rows.
- **Remove:** No MEVA match and no near overlap with a same-class
  annotation. Strict Qwen3.8-27B must also say none of the crops shows
  a person, vehicle, or bike. The prompt treats parked cars absent
  from MEVA as vehicles and tells the teacher not to mark uncertain
  crops empty. The pilot
  oracle checks singleton crops in numbered batches; it retains all
  crops not explicitly reported empty, including invalid replies.
- **Activity:** The answer gives MEVA activity IDs, displayed actor IDs
  and inclusive keyframe ranges. An activity drops out when any of its
  actors lacks a one-to-one track match. A clip with annotated events
  but no mapped ones does not become a negative example.

The pilot oracle applies the same decisions to uncapped tracks and
compares observation recall and precision with plain RT-DETR at both
thresholds. It also scores activity F1 and exact-actor F1. It can
correct an existing box but cannot add a detection absent from the
raw proposals. This is a ceiling for these rules, not
a trained-model result. Fully labeling the separate 20 clips, including
parked cars, would give a better reference for false-positive scoring.

```bash
python -m alive_labeler.sft_trial \
  --sources "$HOME/halo-meva-training-150/sources.txt" \
  --pilot "$HOME/halo-meva-pilot/clips.json" \
  --pilot-detector-results "$HOME/halo-two-detector-results/teacher" \
  --source-cache "$HOME/halo-trace-share/sft-trial/source" \
  --output "$HOME/halo-trace-share/sft-trial-preserved"
```

The 0.01-only run below used the version at `9c03e58e`. The current
command uses the 0.10 cutoff and generates add rows; pass
`--threshold-sweep` to also reproduce the historical sweep. Both versions write Halo `conversation` and
`tools` JSONL columns, a gallery, metrics and a verification ledger.

Tracking retained all 33,330 pilot proposals. Review gained three
matches over the 0.01 detector: one under 40 px and two at least 100 px.
Size-band cells give recall counts and precision; recall uses the
annotation height, and precision uses the proposal height.

| Pilot stage | Overall recall | Overall precision | <40 px | 40–<100 px | ≥100 px |
|---|---:|---:|---:|---:|---:|
| Plain RT-DETR, 0.01 | 179/215 (83.26%) | 0.54% | 62/93; 0.44% | 16/16; 0.39% | 101/106; 0.71% |
| Plain RT-DETR, 0.25 | 154/215 (71.63%) | 8.86% | 46/93; 5.10% | 15/16; 6.44% | 93/106; 16.14% |
| ByteTrack, all proposals | 179/215 (83.26%) | 0.54% | 62/93; 0.44% | 16/16; 0.39% | 101/106; 0.71% |
| Oracle review | 182/215 (84.65%) | 1.15% | 63/93; 0.89% | 16/16; 0.68% | 103/106; 1.85% |

Pilot targets were 101 keep, 12 fix, 17,369 remove and 14,922
unclear. Activity F1 reached 92.41% by type and keyframe and 82.59%
with exact actors. Four of 18 activities lacked a complete actor mapping.

The ten training clips yielded 50 rows: 14 keep, 13 fix, 13 remove
and 10 activity. Eleven track rows covered boxes under 40 px. The
training pool contained 94 keep, 19 fix, 14 remove, 2,754 unclear and
72,072 unchecked removal candidates. Thirteen of 32 annotated training
activities lacked complete actor mappings. Removal targets are teacher
judgments, not verified negatives: a gallery example includes a crop
touching the edge of a visible car. No fine-tuning was run.

| Pilot clip | Tracks / individual calls | 16 singleton crops per call | 64 singleton crops per call |
|---|---:|---:|---:|
| G336 | 9,259 | 648 | 217 |
| G339 | 10,191 | 689 | 213 |
| G329 | 4,298 | 276 | 76 |
| G421 | 4,486 | 316 | 106 |
| G420 | 4,170 | 267 | 73 |

Batch counts group singletons by keyframe and leave multi-box tracks
in individual calls. The training clips span 3,724–11,047 individual
calls each; `metrics.json` gives both estimates for each clip. The
oracle used 645 strict teacher requests, including 493 singleton
batches, for $0.23694. The teacher only checked for empty crops.

A live base Qwen 4B check on the same 16 G336 singleton inputs used
19,663 prompt and 199 completion tokens individually (16 valid replies).
One batched call used 1,656 prompt and 176 completion tokens, but
returned 17 entries for 16 crops and was invalid. The token savings
do not establish a usable review method. The check added about $0.04
of A10G time, including startup.

##### Confidence sweep and tile add targets

MEVA supplies the answers, but the keep/fix/remove rules can only
edit existing proposals. A MEVA box with no proposal cannot be
recovered by a keep or coordinate correction. The tile add pass
now supplies a target for each annotation without a same-class proposal
at IoU ≥ 0.50. If the best available same-class proposal on that keyframe
has IoU ≥ 0.30, the target fixes that proposal in full-frame coordinates.
Otherwise the target adds a box. A proposal cannot be corrected twice on
one frame or taken away from a box it already covers. A track can receive
fixes on several frames, with a separate focused example for each.

| Cutoff | Draft recall (<40 / 40–<100 / ≥100 px) | Before-add ceiling (same bands) | Tracks | Calls with 16 on a sheet |
|---|---:|---:|---:|---:|
| 0.01 | 179 (62 / 16 / 101) | 182 (63 / 16 / 103) | 32,404 | 2,196 |
| 0.02 | 179 (62 / 16 / 101) | 182 (63 / 16 / 103) | 31,380 | 2,132 |
| 0.03 | 179 (62 / 16 / 101) | 182 (63 / 16 / 103) | 29,954 | 2,039 |
| 0.05 | 179 (62 / 16 / 101) | 182 (63 / 16 / 103) | 21,229 | 1,496 |
| 0.10 | 174 (60 / 15 / 99) | 177 (61 / 15 / 101) | 7,184 | 620 |
| 0.15 | 168 (56 / 15 / 97) | 170 (57 / 15 / 98) | 2,980 | 351 |
| 0.25 | 154 (46 / 15 / 93) | 154 (46 / 15 / 93) | 873 | 220 |

The five-clip denominator is 215 (93 / 16 / 106 by band). The historical sweep
filters the same scored proposals, then reruns lossless tracking
at every cutoff. It applies oracle fixes before counting matches;
removal candidates cannot match MEVA because they have less than
0.10 IoU to every same-class annotation on those frames. Use **0.10**:
it is the least review work that still reaches 80% before adds.
The sheet counts are estimates, not valid 4B batches. The report
breaks out proposals, tracks, singletons and call estimates by clip.

Each add input is a 640 × 640 crop from the same native 4 × 4 grid
used by RT-DETR, with numbered proposals and a full-frame tile
outline in a second image. Targets group all misses assigned to a
tile into one list of tile-relative boxes. An empty target requires
both a clean low-score-proposal check and a strict teacher answer
that no person, vehicle or bike is unboxed. The oracle remaps the
exported tile coordinates to the frame before scoring.

The first add trial used a 0.10 IoU overlap guard for positives and reached
179/215. That rule could leave loose boxes below the scoring threshold
without either a fix or an add. Its extra G336 window is no longer eligible
for trial training because G336 is a pilot camera.

At the 0.10 cutoff, the five-pilot oracle recovered 18 matches by fixing
existing boxes and 18 more by adding missed boxes. The final recall was
210/215 (97.67%) at 4.15% precision. Five annotations still had no
one-to-one match. The oracle uses MEVA to choose corrections; it is not
a trained-model result.

| Stage | Recall | Precision | <40 px | 40–<100 px | ≥100 px |
|---|---:|---:|---:|---:|---:|
| Lossless RT-DETR draft | 174/215 | 2.15% | 60/93 | 15/16 | 99/106 |
| Fixes and verified removals | 192/215 | 3.80% | 72/93 | 16/16 | 104/106 |
| Plus adds | 210/215 | 4.15% | 89/93 | 16/16 | 105/106 |

The 18 add boxes were grouped into 14 rows: 13 tiles on G336 and one on
G329. The teacher cleared six empty tiles on G329 and eight on G421.

To reproduce the 60-row review sample, change the command's output path to
`"$HOME/halo-trace-share/sft-trial-fix-add"` and append these arguments:

```bash
  --add-window 2018-03-11.13-50-08.13-55-08.bus.G340:5850 \
  --add-window 2018-03-13.16-05-00.16-10-00.bus.G506:1350
```

The training sample has 13 keep, 12 fix, 11 remove, four add, 11 empty-add
and nine activity rows. Two add rows are in the under-40-pixel band and two
in the 40–<100 px band. All sample clips are outside the held-out cameras.
Strict verification across the run cost $0.04201. No model was trained.

##### MEVA KF1 camera split

Use [the camera split manifest](../meva_camera_split.json) for future SFT
exports. It covers all 28 cameras in the pinned index of 769 annotated
clips. First hold out 6 of 28 cameras for final test; then hold out 4 of
the remaining 22 for validation and use 18 for training. The final test
and training sets each cover all six site/view combinations. Only two
admin cameras are annotated, so validation has no admin camera.

| Site and view | Train cameras / clips | Validation cameras / clips | Final test cameras / clips |
|---|---:|---:|---:|
| Admin indoor | 1 / 25 | 0 / 0 | 1 / 23 |
| Bus indoor | 1 / 16 | 0 / 0 | 1 / 16 |
| Bus outdoor | 3 / 52 | 1 / 33 | 1 / 30 |
| Hospital outdoor | 3 / 74 | 1 / 4 | 1 / 18 |
| School indoor | 4 / 148 | 1 / 44 | 1 / 32 |
| School outdoor | 6 / 171 | 1 / 38 | 1 / 45 |
| **Total** | **18 / 486** | **4 / 119** | **6 / 164** |

The final test draws one camera from each site/view combination.
Validation covers both views and as many sites and site/view combinations
as possible while retaining at least one training camera in every
combination. Within those constraints, each selection minimizes squared
deviation from one fifth of its pool's indoor and outdoor clip counts.
Ties use the order from shuffling sorted camera IDs with seed 27.

Keep all 20 [hand-label clips](hand-label-set.md) out of training. Their
cameras assign 13 clips to the training-camera bucket (evaluate these
separately as seen-camera clips), one to validation and six to final test.
Four pilot clips are eligible for training by camera; G421 is in validation.
No pilot clip is in final test.

For the proposed 150-clip training sample, start with all 473 non-hand-label
clips on training cameras. Draw 75 indoor and 75 outdoor clips, assigning
site quotas proportional to the available clips in each view by largest
remainder. Within each site/view group, shuffle clips per camera with seed
27 and cycle through cameras to fill its quota. Neither validation nor
final test supplies windows or rows to train on.

#### Camera-disjoint SFT export

The full export uses 473 training clips and 118 validation clips. It
reserves the hand-label clips for separate evaluation and does not process
the final-test cameras. Each eligible clip supplies an eight-keyframe
window. Detection and export are separate resumable stages:

```bash
args=(--index "$HOME/halo-meva-annotated-index.txt"
      --output "$HOME/halo-trace-share/meva-sft-full-frame")
python -m alive_labeler.sft_dataset detect "${args[@]}"
python -m alive_labeler.sft_dataset export "${args[@]}"
```

Detection caches RT-DETRv2 4 × 4 proposals in clip-sized files. Export uses
lossless ByteTrack and a default `--threshold` of 0.30. Each row starts with
an outlined full keyframe, followed by a zoom without stretching. Activity
rows show the same zoom over time and omit events without a labelled
keyframe containing all mapped actors. Add and fix targets use integer
full-frame XYXY coordinates from 0 to 1000. Add search windows expand to
contain whole MEVA boxes and identical targets are deduplicated.

A search window is eligible for a Nothing missing check only if it has no
MEVA object missing an adequate retained proposal; lower-scoring proposals
do not affect eligibility. Export uses
`INTEL_OPENROUTER_API_KEY` and defaults to
strict `qwen/qwen3.8-27b` for Remove and Nothing missing checks. Remove
checks show one proposal on a full keyframe and in a zoom, for up to three
keyframes. A Remove row requires every checked frame to be confirmed empty.
Transient verification failures are retried after 1, 2 and 4 seconds.
If all attempts fail, the check is recorded in the ledger and its candidate
is skipped rather than treated as a negative.

Export writes separate `train/` and `validation/` JSONL shards and a shared
verification ledger. Rerun with the same arguments to reuse completed work.
For an existing tiled export, use a new output directory and copy only
`sources.json` and `detections/` from the old output. Keep the source frames
at the paths recorded in the checkpoints. Do the same when changing
`--threshold` or `--verifier-model` to avoid mixing incompatible rows.
Cached answers are used only for the same model. Alternative models
do not request OpenRouter's distillable-text filter; only use one if its
terms permit the intended use. Set `--budget` to the spend threshold;
`--export-workers` allows concurrent clips, so leave room for requests
already in flight. Rows and metrics record the selected model. If export
runs before detection finishes, rerun it to pick up the remaining clips.
Keep the output outside the checkout.

After a complete strict-Qwen export, package 300 human-review items:

```bash
python -m alive_labeler.sft_audit --dataset "$HOME/halo-trace-share/meva-sft-full-frame" \
  --output "$HOME/halo-trace-share/meva-qwen-audit.zip"
```

The seed-27 sample balances 150 remove and 150 nothing-missing rows across
size bands and cameras where available. Nothing-missing windows have no target
box size. Unzip the package and select its JPEGs and
`_annotations.coco.json` in the Intel testing dashboard's gallery uploader.
The COCO `extra.user_tags` carry the Qwen decision and sampling metadata.
For a remove, check every shown crop for a person, vehicle, or bike. For an
empty-add, check whether any such object in the window lacks an adequate box.
Use gallery tags `human_verdict:agree` and `human_verdict:disagree` to record
judgments on the selected images. The package is not imported automatically.

For GPU detection, install the Modal CLI with the local harness dependencies
(`pillow`, `pyyaml`, and `scipy`) and make the Modal token pair available.
Use two existing CPU checkpoints to compare GPU inference on the same images
before replacing the CPU run:

```bash
modal run -m alive_labeler.sft_modal "${args[@]}" --smoke-ids "$clip_a,$clip_b"
modal run -m alive_labeler.sft_modal "${args[@]}"
```

Stop CPU detection after the comparison passes and before starting the second
command. The local runner fetches public MEVA sources and uploads only the
eight keyframes per clip. Modal workers return raw proposals without
spending GPU time downloading the source videos. The runner skips completed
checkpoints. It reserves an estimated maximum compute cost per attempt in
`modal-budget.json`; this is not the Modal invoice.

Per clip, export up to 20 keeps, 20 verified removes, ten numbered
16-crop review sheets, and two verified empty-add tiles. Fixes, positive
adds, and mapped activity targets are not capped. The sheets teach an
explicit list of empty crop numbers; omission means do not remove, not
that a crop necessarily contains an object. The metrics file reports
completion, verification spend, and the row and activity mix per split.

For Halo SFT, use local JSONL with `conversation_field: conversation` and
`tools_field: tools`. Each conversation has two inline JPEGs. Load the
train and validation shards separately, or combine them as a saved
Hugging Face `DatasetDict` with `train` and `validation` splits. Leave
`test_size` unset so Halo uses those splits without reshuffling the
cameras. Use a multimodal checkpoint and disable packing and padding-free
training.

#### Historical staged MEVA KF1 training-trace run

The old local source list is `$HOME/halo-meva-training-150/sources.txt`.
Do not use it for the camera-disjoint SFT export. It contains
150 unique clip IDs from the pinned KF1 index, excluding all five pilot and
all 20 hand-label clips. A seeded sample across site and view groups gives 75
interior and 75 exterior clips, 25 cameras, and seven collection dates. Site
counts: 25 admin, 50 bus, 25 hospital, 50 school. Source start times run from
10:00 to 17:35. This is clip-disjoint, not a camera or site holdout.
The stats are in `$HOME/halo-meva-training-150/stats.json`. Selection sorted
the eligible KF1 index, shuffled each site/view group with seed 27, then
cycled through sorted groups to draw 150 visible-light clips.

After approval, prepare eight keyframes around the earliest supported
activity (or start at frame zero for clips without one) and run strict 27B
with the same 8,192-output, legacy-edit procedure as the bake-off:

```bash
python -m alive_labeler.meva --output "$HOME/halo-meva-training-150" \
  --source-list "$HOME/halo-meva-training-150/sources.txt"
ALIVE_LABELER_HARNESS=procedure ALIVE_LABELER_PROCEDURE_MAX_TOKENS=8192 \
  ALIVE_LABELER_PROCEDURE_FINISH=edit ALIVE_LABELER_MAX_TURNS=12 \
  python -m alive_labeler.pilot --arm teacher --strict-teacher --router-budget 5 \
  --data "$HOME/halo-meva-training-150/clips.json" \
  --output alive_labeler/traces/meva-kf1-train-qwen3.8-27b-150 --falcon-url "$FALCON_URL"
```

The two 27B bake-off repeats project **$2.64 OpenRouter + $2.79 Falcon
compute = $5.43** for 150 clips; budgeting **$8** allows for different clip
density. This excludes idle endpoint time, downloads, and any later training.
Selection used metadata only. No training videos were downloaded and no
trace generation was started.

## Classes and labels

`--mode custom` is the default. It uses the manifest's definitions unless `--classes` points to
a JSON mapping from class names to visual definitions. Use visible criteria; for example, a
helmet occluded by another person is not evidence of absent PPE.

`--mode coco` uses all 80 COCO 2017 categories with canonical IDs as JSON strings. The MEVA
projection maps `"1"` to person, bicycle `"2"` and skateboard `"41"` to bike, and car `"3"`,
motorcycle `"4"`, bus `"6"` and truck `"8"` to vehicle. MEVA scoring excludes COCO categories
without a counterpart. COCO cannot represent every MEVA subtype (e.g. kick scooter). Use
the default custom MEVA definitions for exact coverage and the same taxonomy as the Falcon baseline.

Submitted labels have a `schema_version`, `tracks`, `scene_analysis`, and `events`. Tracks have an
ID, class, boxes and a `motion` label. Each box has a zero-based keyframe index, normalized original-frame
`[x0, y0, x1, y1]` coordinates and an optional detector score.

`scene_analysis` matches intel-v1's 12 fields: `title`, `summary`, `level`, `level_reason`,
`who`, `where`, `what`, `image_quality`, `image_conditions`, `status_at_end`, `next_action`,
and `detector_notes`. The prompt asks for a 3–4 word title, a factual summary of at most 20
words and 140 characters, and a clip-relative timeline. Levels 0–5 mean false alarm, routine,
unusual with context, suspicious, threat to property and threat to life. Image quality is one
of `detect`, `observe`, `recognise` and `identify`.

Events use only the 37 official MEVA activity IDs. Each has `type`, `start_s` and `end_s` (clip-relative),
`actor_track_ids` and `evidence_frames`. Each actor must be in the draft with a box on at least one
listed evidence frame. Scene levels do not add event types.

## Tools

Set `ALIVE_LABELER_HARNESS=guided` (default), `loose`, or `procedure`. All modes start with a
text-only description of the keyframes to ground subsequent detection queries, execute calls in order,
return the remaining turn count, and stop at `ALIVE_LABELER_MAX_TURNS` (default 12).
Guided allows eight tool calls per turn and prompts for one final edit and submit with two turns
left. Loose omits the step guidance and allows up to 16 calls per turn as a safety limit.

Procedure gives the model a numbered checklist and one worked `detect` example. Its first
detector batch uses generic prompts for every class and sampled frame: `person`, `motor vehicle`,
and `bicycle, kick scooter or skateboard` in the MEVA pilot. Other classes use their catalog
definition. The model still has to call `detect`; Python does not prefill the draft before it runs.
Procedure allows eight calls per turn and sizes each detection batch for the full class-by-frame
grid (24 requests in the pilot). It counts Falcon proposals as accepted, then asks the model to
track, inspect, and reject false boxes by ID list or reject an entire track by ID. Draft edits
return changed boxes and track assignments plus counts, rounding only the returned display
coordinates to three decimals. Stored boxes and final labels keep their original precision.

Scene analysis follows intel-v1's whole-frame review, who/what/where, and severity rules.
The prompt shows the MEVA camera and site when supplied, the sampled time window, and unknown
context as null. After `track`, the context includes peak simultaneous Falcon box counts by
class. With two or fewer turns left, procedure directs the model to set scene and events in
one turn using `set_scene` and `set_events`, then call `submit` with an empty argument
object. Procedure requests up to 8,192 output tokens per turn; guided and loose use 4,096.

| Tool | Arguments and result |
|---|---|
| `detect` | `requests`: 1–16 `{frame, prompt: {class, text}}` pairs. Calls Falcon serially and returns the draft with numbered pending observations. |
| `view_frame` | A `frame` index. Returns a numbered FFmpeg overlay (yellow pending, green accepted, red rejected). |
| `view_track` | A `track` ID. Returns a crop strip in frame order. |
| `edit` | An atomic `ops` list. Use `accept`, `reject`, `relabel` and `fix_box` on observation IDs; `merge` and `split` on tracks; `add` for missed boxes. Still accepts `set_scene` and `set_events` operations. |
| `track` | No arguments. Reassociates existing accepted boxes by class and does not fill missing frames. Replaces groupings; run it before manual track repairs and assigning event actors. |
| `set_scene` | A `scene_analysis` object. Replaces the scene analysis. |
| `set_events` | An `events` array. Replaces the MEVA events; use an empty array when no listed activity is visible. |
| `validate` | No arguments. Checks the draft without submitting it. |
| `submit` | No arguments. Returns the validated labels and ends the review. |

Source frames never change. Views are separate image blocks.
The tool schemas in `alive_labeler/draft.py` define all operation arguments.

## Traces and training

A run writes `session.jsonl` (Pi's selected path, with the effective annotation prompt and tool
schemas in its header) and `snapshots/<entry-id>.json` (Python's draft at each assistant/tool step).
`labels.json` contains the submitted result.
Pilot traces and native grounding responses are stored under the Git-ignored `alive_labeler/traces/`
directory, with a separate directory per run and no upload to White Circle.

```bash
python -m alive_labeler.export halo "$HOME/halo-meva-reviews/$clip/session.jsonl" > train-row.jsonl
python -m alive_labeler.export white-circle "$HOME/halo-meva-reviews/$clip/session.jsonl" > scoring-row.jsonl
```

The Halo row includes all model turns and tool calls. Pi's OpenAI adapter sends an image-bearing
tool result as a text tool message followed by a synthetic user image message. The exporter
keeps that order but replaces OpenAI's `image_url`, which Halo refuses, with Halo's inline
`image` part. Use raw VLM SFT with `conversation_field: conversation`, `tools_field: tools`,
`train_on_completions_only: true` and the Qwen assistant marker `"<|im_start|>assistant\n"`.
Keep last-assistant-only training and packing off. Use only successful traces on the training split
with cleared output rights; split at the source or scene level before sampling.

Windowed sessions keep the original tool-result images in `session.jsonl` and record
the placeholder and omitted tool-call IDs per model turn in `annotationViewContext`.
Use `alive_labeler.export halo <session.jsonl> --turn N` to replay the context and
response for assistant turn N with that turn's image omissions. Do not use these rows
with an all-assistant loss: it would supervise earlier responses with the wrong image
history. Halo's current VLM SFT path does not support last-assistant-only loss; the
replay rows are not ready for that trainer without a loss-mask change.

The White Circle row matches Halo's `ScoringSample` prompt, completion, tools and final answer.
It is text-only and does not send anything to the API. Use it to score tool use and consistency
with the stated evidence. See the [candidate failure tests](failure-modes.md).
Pixel accuracy is measured in the local eval.

## Evaluation

Keep the five pilot clips identical across baselines: Falcon with fixed prompts and ByteTrack,
base Qwen3-VL-4B with Pi's tools, teacher with Pi's tools, and base Qwen boxing raw frames without
tools. The review CLI handles the two tool-assisted baselines.

### Raw full-frame and tiled grounding

The raw benchmark uses the same five clips without Falcon or a tool loop.
Gemini uses `box_2d` in YXYX order; Qwen and Opus use `bbox_2d` in XYXY
order. All are integer 0–1000 coordinates relative to the input image.
Each request streams up to 8,192 output tokens. The tiled arm takes four
unscaled 2×2 crops with 15% overlap along each full-frame axis. It maps
boxes back to the original frame and suppresses cross-tile same-class
duplicates at IoU ≥ 0.5, favoring boxes farther from interior crop edges.
ByteTrack runs separately on each arm's boxes, with uniform confidence.
Stationary-ignore mAP can differ from strict mAP only after linking:
singleton boxes are not classified as stationary.

```bash
python -m alive_labeler.raw_benchmark --data "$HOME/halo-meva-pilot/clips.json" \
  --model qwen --mode tile --budget 0.65 --output alive_labeler/traces/raw-benchmark-qwen-tile
```

Use `INTEL_OPENROUTER_API_KEY` for live runs. The strict Qwen route does
not fall back to a non-distillable provider. Gemini and Opus are comparison
only. The runner saves each request, its latency and provider usage, and
the raw and tracked boxes. It stops admitting new batches when reported
spend projects over the arm budget.

The archived Gemini full-frame run used the exact same grounding prompt
on all 40 keyframes. Replaying it adds ByteTrack scores without another
model call. Individual clip latencies were not saved in that run.
Opus 5.5 advertises image support as `anthropic/claude-opus-5.5`, but the
only route allowed by this account returned HTTP 404 from Google Vertex.
Neither Opus arm produced a prediction.

| Arm | Stage | MEVA recall | <40 px | 40–<100 px | ≥100 px | Boxes | mAP50 | Stationary-ignore mAP50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gemini full frame (archive) | Raw | 122/215 (56.74%) | 16/93 | 15/16 | 91/106 | 482 | 10.32% | 10.32% |
| Gemini full frame (archive) | ByteTrack | 106/215 (49.30%) | 15/93 | 15/16 | 76/106 | 458 | 8.67% | 35.18% |
| Gemini tiles | Raw | 130/215 (60.47%) | 23/93 | 14/16 | 93/106 | 619 | 7.84% | 7.84% |
| Gemini tiles | ByteTrack | 110/215 (51.16%) | 18/93 | 14/16 | 78/106 | 567 | 6.57% | 27.14% |
| Strict Qwen3.8 27B full frame | Raw | 62/215 (28.84%) | 17/93 | 9/16 | 36/106 | 606 | 1.90% | 1.90% |
| Strict Qwen3.8 27B full frame | ByteTrack | 45/215 (20.93%) | 8/93 | 5/16 | 32/106 | 380 | 1.98% | 2.62% |
| Strict Qwen3.8 27B tiles | Raw | 114/215 (53.02%) | 18/93 | 13/16 | 83/106 | 672 | 5.40% | 5.40% |
| Strict Qwen3.8 27B tiles | ByteTrack | 100/215 (46.51%) | 13/93 | 11/16 | 76/106 | 586 | 5.04% | 9.95% |

Tiling added eight raw matches for Gemini, seven of them under 40 px.
For Qwen it added 52 raw matches, mostly at 100 px or taller. ByteTrack
reduced recall for all four arms. Gemini's tiled run improved recall but
lowered mAP50 and stationary-ignore mAP50 relative to full frame.

Each entry below is **usage cost / wall seconds (sum of request seconds)**.
Requests overlapped within each clip, so the sum can exceed wall time.
An em dash means that the archived run did not record latency. G336's
Gemini tile wall time comes from the first run's log because the resumed
run reused that completed clip.

| Clip | Gemini full frame | Gemini tiles | Strict Qwen full frame | Strict Qwen tiles |
|---|---:|---:|---:|---:|
| G336 | $0.30970 / — | $0.67913 / 136.95 (442.12) | $0.02729 / 101.47 (215.52) | $0.03039 / 81.52 (279.32) |
| G339 | $0.21053 / — | $0.47575 / 99.53 (327.49) | $0.02406 / 162.38 (216.25) | $0.03019 / 174.09 (280.93) |
| G329 | $0.08426 / — | $0.32425 / 76.32 (237.74) | $0.00403 / 7.35 (25.93) | $0.00819 / 19.37 (67.97) |
| G421 | $0.22036 / — | $0.42713 / 216.78 (446.88) | $0.00944 / 20.81 (77.52) | $0.01299 / 31.35 (117.54) |
| G420 | $0.05519 / — | $0.21053 / 122.17 (284.03) | $0.00312 / 4.84 (12.47) | $0.00508 / 10.20 (34.35) |
| Total cost | $0.88004 | $2.11680 | $0.06793 | $0.08684 |

The completed arms recorded $3.15160, including $0.88004 for the archive
and excluding any charges from the abandoned Gemini tile attempts. The
first Gemini tile run stopped in G339 when a stream ended without a
finish reason. The rerun reused G336 and completed all five clips. In
the completed outputs, both Gemini arms had no invalid responses or
truncations. Qwen full frame had 10/40 invalid responses, one invalid box
row, and one truncation; Qwen tiles had 48/160 invalid responses, zero
invalid box rows, and one truncation. Truncations can also count as
invalid responses. G420 had no MEVA annotations; Qwen's no-object replies
there were plain text rather than JSON and count as invalid (8 full-frame,
32 tiled).

To generate the side-by-side G336 small-person gallery, use
`python -m alive_labeler.raw_gallery` with the same `--data` manifest,
`--output "$HOME/halo-trace-share/raw-grounding.html"`, and one
`--arm LABEL TRACE_DIRECTORY` per arm.

#### Base Qwen3-VL 4B and GLM 5.4

For the base `Qwen/Qwen3-VL-4B-Instruct` comparison, set `QWEN_URL` to
the Hugging Face endpoint's OpenAI-compatible base URL (including `/v1`)
and `ALIVE_LABELER_API_KEY` to its credential. Use `--model qwen4b`, with
one run each for `--mode frame` and `--mode tile`. Both use the same
grounding prompt, 8,192-token streaming cap, and scoring as the other
arms. Full-frame input is resized to fit the harness's 1,310,720-pixel
budget. The 1,104 × 621 or 1,104 × 617 tiles already fit and are not
resized. Cost is estimated at $1/hour from clip wall time, not from
OpenRouter usage; it excludes endpoint startup and idle time.

| Base Qwen 4B arm | Stage | MEVA recall | <40 px | 40–<100 px | ≥100 px | Boxes | mAP50 | Stationary-ignore mAP50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full frame | Raw | 79/215 (36.74%) | 2/93 | 3/16 | 74/106 | 291 | 6.05% | 6.05% |
| Full frame | ByteTrack | 68/215 (31.63%) | 2/93 | 0/16 | 66/106 | 248 | 5.31% | 7.38% |
| Tiles | Raw | 121/215 (56.28%) | 18/93 | 14/16 | 89/106 | 644 | 7.22% | 7.22% |
| Tiles | ByteTrack | 109/215 (50.70%) | 16/93 | 14/16 | 79/106 | 516 | 6.97% | 15.51% |

Tiled 4B matched seven more boxes than tiled strict 27B and nine fewer
than tiled Gemini before ByteTrack. Both Qwen models matched 18/93
boxes under 40 px, compared with 23/93 for Gemini tiles. The results
compare the served arms, not model size in isolation: the endpoint and
full-frame input sizes differ.

Each cell is estimated cost / wall seconds (sum of request seconds).

| Clip | Base Qwen 4B full frame | Base Qwen 4B tiles |
|---|---:|---:|
| G336 | $0.11923 / 429.24 (1358.64) | $0.13480 / 485.27 (1789.12) |
| G339 | $0.05362 / 193.05 (257.36) | $0.01152 / 41.47 (164.12) |
| G329 | $0.00213 / 7.66 (27.75) | $0.00658 / 23.68 (81.76) |
| G421 | $0.00638 / 22.96 (85.26) | $0.00942 / 33.91 (128.29) |
| G420 | $0.00100 / 3.62 (13.04) | $0.00248 / 8.93 (33.97) |
| Total cost | $0.18237 | $0.16479 |

Full frame had 7/40 invalid responses and tiles had 7/160; all 14 were
truncated and none produced invalid box rows. G336 accounted for 13 of
the 14 truncations. The benchmark estimated $0.35 in clip compute and
the endpoint was paused after both arms.

OpenRouter lists `z-ai/glm-5.4` with text, image and video inputs and text
output. After Baseten was enabled, the one-image request still returned
HTTP 404 with `enforce_distillable_text` and `require_parameters`: no
eligible distillable endpoint. Without those flags, Baseten returned usable
boxes. It requires reasoning, so the benchmark requests low reasoning
effort within the same 8,192-token cap. Run `--model glm` with `--mode
frame` or `--mode tile`. Both pin Baseten without fallback and use
`bbox_2d` in XYXY order on a 0–1000 grid. The traces are comparison only
and not training-eligible.

| GLM 5.4 on Baseten | Stage | MEVA recall | <40 px | 40–<100 px | ≥100 px | Boxes | mAP50 | Stationary-ignore mAP50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full frame | Raw | 0/215 | 0/93 | 0/16 | 0/106 | 324 | 0.00% | 0.00% |
| Full frame | ByteTrack | 0/215 | 0/93 | 0/16 | 0/106 | 85 | 0.00% | 0.00% |
| Tiles | Raw | 0/215 | 0/93 | 0/16 | 0/106 | 544 | 0.00% | 0.00% |
| Tiles | ByteTrack | 0/215 | 0/93 | 0/16 | 0/106 | 81 | 0.00% | 0.00% |

No decoded box reached IoU 0.5 against any MEVA annotation, even without
class matching. The best same-class IoUs were 0.321 full frame and 0.286
tiled. Swapping X and Y before tile remapping did not recover any matches.
These results are for this prompt and route.

Each cell is cost / wall seconds (sum of request seconds). Costs include
the upstream BYOK usage reported by OpenRouter.

| Clip | GLM 5.4 full frame | GLM 5.4 tiles |
|---|---:|---:|
| G336 | $0.16867 / 110.57 (223.31) | $0.40749 / 198.83 (594.21) |
| G339 | $0.15414 / 114.20 (209.19) | $0.12877 / 89.19 (194.44) |
| G329 | $0.03508 / 8.82 (28.12) | $0.06228 / 25.23 (86.24) |
| G421 | $0.07557 / 29.80 (83.99) | $0.18320 / 88.29 (253.83) |
| G420 | $0.03085 / 3.49 (12.48) | $0.04377 / 11.38 (38.10) |
| Total cost | $0.46431 | $0.82551 |

Full frame had 8/40 invalid responses, two invalid box rows and five
truncations. Tiles had 27/160 invalid responses, ten invalid box rows
and nine truncations. Truncations can also count as invalid responses.

### Raw Qwen3-VL grounding

Run `clip` for one request containing all marked keyframes, or `frame` for one request per
keyframe. Both ask for integer `bbox_2d` coordinates on the model's 0–1000 grid and convert to
normalized `xyxy` for scoring. Both request up to 8,192 output tokens. There is no detector,
tracking, event prediction or Pi tool loop.

```bash
python -m alive_labeler.raw_qwen --data "$HOME/halo-meva-pilot/clips.json" \
  --url "$QWEN_URL/v1" --model Qwen/Qwen3-VL-4B-Instruct --mode frame \
  --old alive_labeler/traces/qwen-raw-five-clip \
  --output alive_labeler/traces/qwen4b-native-frame
```

Set `ALIVE_LABELER_API_KEY` to the endpoint credential. Omit `--old` when the archived 0–1
predictions are unavailable. Mean best IoU averages, for every MEVA box, the highest IoU
with a predicted box of the same class in the same frame, using zero when there is no
candidate. This metric measures both coverage and localization. In both native arms every
prediction is a singleton, so stationary-ignore cannot improve their score.

In the original five-clip runs, native frame mode returned 117 valid boxes from 4B and 98 from 8B.
The 2048-token output limit cut off 17 of 40 responses for 4B and 20 of 40 for 8B. The scorer
counted those frames as empty because their JSON did not parse. These scores measure usable
output under that limit.

| No-tools model and prompt | MEVA recall | Strict mAP@0.5 | Stationary-ignore mAP@0.5 | Mean best IoU |
|---|---:|---:|---:|---:|
| 4B original normalized 0–1, clip request | 2.33% | 0.19% | 0.84% | 0.02583 |
| 4B native 0–1000, per-frame requests | 24.65% | 4.02% | 4.02% | 0.21013 |
| 4B native 0–1000, streamed per-frame requests at 8,192 | 26.51% | 2.97% | 2.97% | 0.22798 |
| 8B native 0–1000, per-frame requests | 11.16% | 0.98% | 0.98% | 0.12289 |

Native frame runs used 126,098 tokens in 860 seconds on 4B and 131,597 tokens in 1122 seconds
on 8B. The comparison to the original 4B run changes both the prompt and image batching,
so it does not isolate the effect of the coordinate format. The native comparison does not
show a benefit from moving to 8B under the same output limit.
Native clip mode timed out on both sizes; only 4B saved a completed clip response (G336).
JSON responses and metrics are in `alive_labeler/traces/qwen4b-native-frame/`,
`alive_labeler/traces/qwen8b-native-frame/`, and
`alive_labeler/traces/qwen-raw-five-clip/`.

The first 8,192-token 4B per-frame attempt timed out before completing a clip while
waiting for a buffered response. The native runner now reads the completion stream and
joins its text before parsing the same JSON format. A streamed G336 keyframe request
reported 2,183 prompt tokens and 8,192 completion tokens within Qwen's 32,768-token
context, but ended with `finish_reason: length`.
The full streaming rerun in `alive_labeler/traces/qwen4b-native-frame-8k-stream/`
finished all 40 requests in 3,067.38 seconds. Its largest prompt plus completion was
10,375 tokens. Sixteen responses hit the cap and did not decode (all frames in G336
and G339); the other 24 produced 183 valid boxes. It used 224,533 tokens, or 44,906.6
per clip, with 8 model requests and no tool calls per clip. At $1/hour for active
A10G time, the estimate is $0.17041 per clip. IDF1 was 6.53%; 50% recall was not
reached and the raw runner does not score events. Compared with the old 2,048-token
native run, recall and mean best IoU rose, while both indicative mAP metrics fell.

In the separate Pi tool loop, the initial draft is empty and the first model turn describes
the frames without tools. A later `detect` call appends Falcon boxes (pending in guided and loose,
accepted in procedure) without replacing earlier detections. `edit` can accept, reject, relabel, resize or add
boxes. `track` can regroup accepted boxes without changing their coordinates. The model
gets the draft as structured tool output and cannot read or write saved `detections.json`.
The standalone Falcon baseline writes that file; the review runner does not load it.

With one successful review subdirectory per clip ID:

```bash
python -m alive_labeler.eval --model pi --data "$HOME/halo-meva-pilot/clips.json" \
  --reviews "$HOME/halo-meva-reviews"
```

**Recall at IoU 0.5 against annotated MEVA tracks is the headline object metric.** MEVA annotates
tracks during labeled activities, not every moving or stationary object in the frame
(*MEVA Annotation Definitions*, p. 21). Precision
and mAP against MEVA are indicative only; a real object outside an annotated activity may count
as an unmatched prediction. A single frame cannot establish motion; object detection and
motion classification are separate tasks.

`--stationary-ignore` also reports mAP without penalizing unmatched stationary predictions.
A track is stationary if it has at least two boxes and no pair of centers is farther than 0.25
in Euclidean distance after normalizing horizontal and vertical movement by the pair's mean
box width and height. Single-box tracks are not exempt; their `motion` is reported as `moving`,
which here means not shown to be stationary. Matches and recall are unchanged. The relaxed
score is a diagnostic, not a replacement for exhaustive hand labels.

Create the hand-labeling package from cached Falcon detections:

```bash
python -m alive_labeler.coco_export --data "$HOME/halo-meva-pilot/clips.json" \
  --detections alive_labeler/traces/live-meva-serial-falcon \
  --teacher alive_labeler/traces/live-meva-serial-teacher \
  --output "$HOME/halo-meva-pilot/falcon-prelabels.coco.zip"
```

The package contains flat JPEG filenames, `_annotations.coco.json` for Falcon boxes,
`clip-analysis.json` for clip-level labels, and CC BY 4.0 attribution. The sidecar ties clip
keyframes to their COCO image IDs and preserves MEVA events, source windows, evidence frames
and MEVA actor tracks separately from Falcon boxes. The optional teacher run supplies all of
`scene_analysis` from its submission or latest available draft, marked with its provenance.
When neither is available the scene stays blank.

The dashboard gallery uploader reads COCO image tags only; it does not import boxes,
scene analysis or events. The machine ingestion route for Alive events already persists
detector cycles and clip-level analysis metadata; raw-media ingestion ignores both.
The [hand-label set proposal](hand-label-set.md) describes a minimal dashboard import and editor change.

The Pi eval reports calls and
model tokens from the session; detector tokens are separate from model inference. For events, score
micro precision/recall/F1 over unique (clip, activity, keyframe) labels only on the union of sampled
annotated MEVA windows. The score does not evaluate actor association or mark unlabeled frames as
negatives. No live vLLM, Falcon, teacher or White Circle endpoint is provisioned by this code.
