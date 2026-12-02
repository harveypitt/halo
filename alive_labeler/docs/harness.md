# CCTV labeling harness

The harness gives Qwen a clip as an ordered list of keyframes and a list of class names with visual definitions. Falcon proposes boxes. Qwen checks the proposals in context, retains the ones that match, and asks ByteTrack to associate them across frames. The output uses the same schema whether Qwen used tools or drew the boxes itself.

## Agent loop

The initial turn contains the requested classes, the numbered keyframes and a system prompt. The model can request one tool per turn. The harness validates the request, executes it against the current clip and appends the result. The model adapter resolves frame references into images for the initial turn and for `view`. A valid `submit_labels` ends the episode. An invalid call returns a short error and spends a turn. If the budget runs out, the episode fails; it does not return a partial label set.

The system prompt directs the agent to detect plausible objects, inspect uncertain boxes using crops or frames, link only accepted candidates, and make claims only about visible events. It keeps caller-supplied classes separate from instructions and rejects identity or intent guesses. An empty track list is valid when no object matches.

Python keeps the loop, data validation and trace writer in the same runtime as the loader, eval and ByteTrack adapter. This follows the [Pi harness](https://github.com/alive-robotics/intel-model-pipeline) pattern of an explicit tool allowlist and a turn budget. It does not give the model Pi's filesystem tools or a shell. The first implementation accepts injected model, detector and tracker functions. It has no dependency on a serving API.

## Tools

| Tool | Arguments | Result |
| --- | --- | --- |
| `detect` | `{frame, class, text_prompt}` | Falcon candidates for the frame and requested class. Each has a harness-assigned `id`, normalized `box`, and a `score` when reported by the detector. Prompt text can refine a class but cannot introduce a new one. |
| `view` | `{frame, box?}` | A frame or crop, with its coordinates in the original frame. The trace stores the reference; the model adapter supplies the pixels. |
| `track` | `{candidate_ids}` | Tracks over the selected candidates, associated per class. The tracker sees only accepted candidate IDs for the clip. It does not create detections for skipped frames. |
| `submit_labels` | The label object below. | The validated output. A submission may contain boxes Qwen drew or corrected itself. |

`frame` is a zero-based keyframe index. A `box` is `[x_min, y_min, x_max, y_max]` in the original image with all values in `[0, 1]` and positive width and height. Keep a crop's origin and scale so the model adapter can map crop coordinates back to the original image.

The ByteTrack adapter assigns IDs to the selected observations and returns their original boxes. Leave missing boxes absent in the pilot. Test interpolation as a separate change if later evaluations need denser tracks.

## Label format

```json
{
  "tracks": [
    {
      "id": "1",
      "class": "person",
      "boxes": [
        {"frame": 0, "box": [0.24, 0.18, 0.35, 0.74], "score": 0.92},
        {"frame": 2, "box": [0.36, 0.19, 0.48, 0.75], "score": 0.86}
      ]
    }
  ],
  "description": "A person crosses the paved area from left to right."
}
```

Track IDs are unique within the clip. Each track has one caller-supplied class and at most one box per frame, in frame order. Confidence is optional. The eval must disclose its fixed fallback score and deterministic tie rule when an output has no confidence. The harness checks that the description is nonempty. Score its accuracy and adherence to the one- or two-sentence limit separately from box and track quality.

## Trace format and scoring

Write one JSON object per line in event order. Every event has `schema_version`, `run_id`, `seq`, `timestamp` in UTC, `kind`, and `data`. Each episode has these event kinds:

| Kind | Data |
| --- | --- |
| `start` | Clip ID, seed, requested model, model-facing prompt and ordered frame references. |
| `model_turn` | Public model response and tool call, actual model and provider when reported, input and output tokens, and reported cost in USD. Unavailable usage values are null. |
| `tool_call` | Tool name and arguments with a per-turn ID. |
| `tool_result` | The same ID and the result or a safe error code. Store boxes and frame references, not image bytes or signed URLs. |
| `finish` | Run status and validated labels, or the reason no labels were returned. |

Keep raw traces out of Git. Before exporting, check that all image references resolve to redistributable media, scan and redact secrets, and remove private paths, signed URLs and hidden provider reasoning. Store resolved model versions, detector versions and the exact split alongside the run. Record GPU type and hours separately from per-request cost.

The local eval scores geometric and track accuracy against held-out annotations. White Circle does not calculate those metrics from this JSONL. Its [Halo reward integration](https://whitecircle.com/halo/docs/agent-docs/training-methods/grpo/rewards/whitecircle) submits ordered events and scores the completion against configured policies or a checklist. For this project, the checklist should score valid output, evidence for the event description, and whether the final response followed the tool results. Tool calls and results provide context. Report checklist results separately from matching metrics, and verify ingestion and costs before listing White Circle as a used platform.

## SFT rows

Use the `start` event's item order to place keyframe images in the user message as `{"type":"image","image":…}` parts. Add the class definitions and labeling instructions as a text part. Put the validated label JSON from `finish` in the assistant text. This gives Halo a regular `conversation` row with multiple images, rather than a video or a trace blob. The first SFT target is direct labeling; do not train it on tool markup or reasoning. Keep demonstrations for tool use as a separate experiment with matching inference and training templates.

Export only successful runs on the training split with cleared output rights. Keep pilot and final evaluation sources separate from training at the scene or recording level. Halo's runtime collator supports multiple image parts; use raw image rows and budget image tokens before enabling a run. The current environmental GRPO path does not accept image observations.

## Baselines

Use the same five MEVA pilot clips, class definitions and ordered keyframes for all four runs. Keep the Falcon configuration identical where it is used. Freeze baseline A's fixed prompts, the detector threshold and the keyframe stride before running the pilot.

| Run | Model and tools |
| --- | --- |
| A | Falcon Perception with a fixed class prompt and confidence threshold, plus ByteTrack for association. No Qwen or event description. |
| B | Base Qwen3-VL-4B with Falcon, view and ByteTrack. |
| C | Qwen3-VL-235B-A22B teacher with the same tools and turn budget as B. |
| D | Base Qwen3-VL-4B on the raw keyframes with no detector, crop or tracker. It emits the same label JSON directly. |

Report box mAP@0.5, micro-averaged box precision and recall at IoU 0.5, track IDF1, calls by tool, tokens and cost per clip. Count a prediction as matched at most once, on the same frame and class. Compare precision at comparable recall to catch a reviewer that improves precision by dropping hard positives. On classes absent from the clip, predictions still count as false positives. Label failed runs and unavailable usage separately from zeros. A later held-out comparison should include class prompts not used for training.

### Run the MEVA pilot

From the repo root, install `alive_labeler/requirements.txt` in a Python 3.12 environment with FFmpeg and FFprobe on PATH:

```sh
python -m pip install -r alive_labeler/requirements.txt
python -m alive_labeler.meva --output "$HOME/halo-meva-pilot"
python -m alive_labeler.eval --model mock --data "$HOME/halo-meva-pilot/clips.json" --seed 0
```

The loader caches the five source videos and pinned Kitware KPF files outside Git. The manifest holds eight JPEG
keyframes per clip at a stride of 15 decoded frames by default. Each frame records its source index; label frame
indices are zero-based positions in the keyframe list. Boxes are clipped and normalized to the video dimensions.
The loader maps MEVA's `bicycle` class to `bike` and preserves KPF track IDs as strings. One source has no
annotated tracks and serves as a negative example; absence of an annotation is not proof of object absence.

Source: [Multiview Extended Video with Activities (MEVA)](https://mevadata.org/) by Kitware Inc. and the
Intelligence Advanced Research Projects Activity (IARPA), under [CC BY 4.0](https://mevadata.org/resources/MEVA-data-license.txt).
The pilot changes the source by selecting and re-encoding frames and converting its annotations to the harness format.

The mock substitutes fixed detections for GPU inference. It exercises ByteTrack and scoring, but its scores
do not measure model quality. For a Falcon server already running, use `--model falcon --falcon-url URL` with
its full `/v1/predictions` URL. Falcon's official response has no box confidence, so those detections are
unranked and pass the client threshold; the threshold applies only to backends that supply per-box scores.
The CLI does not create a server.

The report uses interpolated AP over score thresholds and averages it across classes with ground truth.
Unscored boxes are tied. Compare runs with the same `--matched-recall` (default 0.5): the metric is the best
micro precision at a score cutoff reaching at least that recall, or null if no cutoff reaches it. IDF1
uses a global one-to-one assignment of predicted and true track IDs within each clip and class. The report
counts each class/frame detector request and each class/clip tracker invocation. Unknown token counts are null.

## Serving plan

Use a dedicated [Hugging Face Inference Endpoint](https://huggingface.co/docs/inference-endpoints/engines/vllm) with vLLM for 4B. Put Falcon in a separate [custom container endpoint](https://huggingface.co/docs/inference-endpoints/guides/custom_container) with its official inference server. Check a multi-image request and a tool call before starting the pilot. These are dedicated endpoints, not the shared Hugging Face Inference Providers catalog, which did not list either model. Use GCP Spot only if the dedicated endpoints are unavailable or exceed the pilot budget. Neither route was provisioned for this skeleton.

Use OpenRouter for the 235B teacher. Enforce distillable text routing and record the serving provider. OpenRouter lists the model and tool support, but publication and distillation rights for a selected route still need confirmation. Do not export training data from an unverified route. For an on-premises run, replace both endpoint URLs with local vLLM and Falcon servers and keep tracing local.

## CPU check

Run `pytest -m cpu tests/cpu/test_alive_labeler_harness.py` from the repository root. The tests use injected backends and make no network requests.
