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
The teacher arm runs `qwen/qwen3.5-397b-a17b` on OpenRouter using
`INTEL_OPENROUTER_API_KEY` and requests a distillable route first.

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

### Live pilot attempt

On the five-clip pilot manifest, one Falcon smoke request for `person` on G336 keyframe 0
returned six boxes and 592 input / 20 output tokens in 0.96 s with the 512 px and 128-token
limits above. Two native-size requests timed out. The subsequent bounded Falcon + ByteTrack
run also timed out waiting for a prediction response and completed zero clips; the Qwen and
teacher arms were not started. There are no comparable five-clip scores or per-clip costs
from this attempt.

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
ID, class and boxes. Each box has a zero-based keyframe index, normalized original-frame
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

| Tool | Arguments and result |
|---|---|
| `detect` | A frame and `prompt: {class, text}`. Returns the draft with numbered pending observations. |
| `view` | Either `frame` or `track`. Returns a numbered FFmpeg overlay (yellow pending, green accepted, red rejected) or a crop strip in frame order. |
| `edit` | An atomic `ops` list. Use `accept`, `reject`, `relabel` and `fix_box` on observation IDs; `merge` and `split` on tracks; `add` for missed boxes. Use `set_scene` and `set_events` to replace those fields. |
| `track` | No arguments. Reassociates accepted boxes by class, replacing groupings; run it before manual track repairs and assigning event actors. |
| `validate` | No arguments. Checks the draft without submitting it. |
| `submit` | No arguments. Returns the validated labels and ends the review. |

Source frames never change. Views are separate image blocks.
The tool schemas in `alive_labeler/draft.py` define all operation arguments.

## Traces and training

A run writes `session.jsonl` (Pi's selected path, with the effective annotation prompt and tool
schemas in its header) and `snapshots/<entry-id>.json` (Python's draft at each assistant/tool step).
`labels.json` contains the submitted result.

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

The White Circle row matches Halo's `ScoringSample` prompt, completion, tools and final answer.
It is text-only and does not send anything to the API. Use it to score tool use and consistency
with the stated evidence. Pixel accuracy is measured in the local eval.

## Evaluation

Keep the five pilot clips identical across baselines: Falcon with fixed prompts and ByteTrack,
base Qwen3-VL-4B with Pi's tools, teacher with Pi's tools, and base Qwen boxing raw frames without
tools. The review CLI handles the two tool-assisted baselines. Raw Qwen still needs a runner.

With one successful review subdirectory per clip ID:

```bash
python -m alive_labeler.eval --model pi --data "$HOME/halo-meva-pilot/clips.json" \
  --reviews "$HOME/halo-meva-reviews"
```

Object metrics include mAP@0.5, precision at matched recall and IDF1. The Pi eval reports calls and
model tokens from the session; detector tokens are separate from model inference. For events, score
micro precision/recall/F1 over unique (clip, activity, keyframe) labels only on the union of sampled
annotated MEVA windows. The score does not evaluate actor association or mark unlabeled frames as
negatives. No live vLLM, Falcon, teacher or White Circle endpoint is provisioned by this code.
