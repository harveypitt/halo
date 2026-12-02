# Proposed MEVA KF1 hand-label set

Keep these 20 clips separate from the five pilot clips. The IDs are from the pinned Kitware
annotation index and the indoor/outdoor flags are from its camera daily status file. Counts are
activity instances over the source clip. Use them to choose excerpts, then verify what is
visible in each sampled frame. The selection favors variety over estimating prevalence.

The list spans four sites, seven collection dates, 16 cameras, nine interior views and 11
exterior views. Clip timestamps range from 10:15 to 17:10; this is not a night or low-light
benchmark. The list uses metadata only. No proposed source video has been downloaded or exported.

| MEVA KF1 clip ID | Why include it |
| --- | --- |
| `2018-03-05.13-15-00.13-20-00.bus.G506` | Outdoor bus view with 31 activities: turns, unloading and door interactions. |
| `2018-03-05.13-20-01.13-25-01.school.G419` | Sparse indoor school view: four events, including opening a facility door. |
| `2018-03-05.14-05-00.14-10-00.hospital.G436` | Sparse outdoor hospital view with a turn and a conversation. |
| `2018-03-07.10-55-07.11-00-07.school.G339` | Busy morning exterior: 159 events, including bicycle riding, turns and unloading. |
| `2018-03-07.11-05-00.11-10-00.admin.G326` | Indoor admin view with both opening and closing a facility door. |
| `2018-03-07.11-10-00.11-15-00.bus.G508` | Indoor bus-site view with eight events, including person-to-person interaction. |
| `2018-03-07.17-00-05.17-05-05.hospital.G341` | Late-day hospital exterior: 120 events spanning vehicles, doors and people. |
| `2018-03-07.17-05-00.17-10-00.school.G419` | Indoor control without annotated activities; still label every visible object. |
| `2018-03-09.10-15-01.10-20-01.admin.G329` | Morning indoor admin view: facility-door activity and conversation. |
| `2018-03-09.10-35-01.10-40-01.hospital.G301` | Sparse outdoor hospital view: one annotated conversation. |
| `2018-03-11.11-45-00.11-50-00.school.G330` | Densest candidate: 254 indoor activity instances for a challenging people-heavy view. |
| `2018-03-11.12-00-00.12-05-00.school.G299` | Midday indoor view with embraces, phone use and facility-door interactions. |
| `2018-03-11.14-15-01.14-20-01.school.G639` | Different outdoor school camera with right turns and conversations. |
| `2018-03-11.16-25-00.16-30-00.bus.G331` | Late indoor bus view with four activities, including a facility-door opening. |
| `2018-03-12.10-25-01.10-30-01.school.G328` | Outdoor school view with loading, turns and social interactions. |
| `2018-03-12.11-00-00.11-05-00.hospital.G341` | Same hospital camera as the late-day clip, with unloading, turns and embraces. |
| `2018-03-13.16-05-00.16-10-00.bus.G505` | Sparse bus exterior with three vehicle activities, including left and right turns. |
| `2018-03-15.14-50-04.14-55-04.bus.G340` | Bus exterior with bicycle riding and vehicle loading in the activity mix. |
| `2018-03-15.15-00-07.15-05-07.hospital.G436` | Busy hospital exterior with cycling and turns; contrasts with the sparse G436 clip. |
| `2018-03-15.15-40-01.15-45-01.admin.G326` | Low-density indoor admin view, later in the day and on another collection date. |

After approval, choose one short excerpt per source clip and sample eight keyframes. Anchor
positive excerpts to a listed activity, include an activity-free control, and preserve
source-frame IDs and timestamps. Hand-label all visible people, vehicles and bikes in those
keyframes, including objects MEVA did not label. Review clip-level scene fields and events
separately. Falcon boxes, teacher text and MEVA events are suggestions for reviewers to verify.

## Dashboard integration

- The gallery's `DirectUploadController.create_batch/2` calls `Media.Coco.parse_tags_map/1`;
  this only reads `images[].extra.user_tags` and ignores COCO boxes and categories. The gallery
  has no clip-analysis sidecar importer.
- `POST /api/ingestion/items/alive_event` and the corresponding completion route persist
  detector `prediction_metadata.cycles` and an `alive_vlm_analysis` prediction on a `MediaItem`.
  The latter is clip-scoped (empty `frame_scope`) and accepts a flexible
  `prediction_metadata` map. The `raw_media` route ignores detection and analysis payloads.
- The video editor exposes only `title`, `summary`, `detail`, `is_threat` and `false_alarm`.
  Its save path calls `Labels.create_analysis_edit/1`; that stores original/amended JSON in an
  immutable analysis label and leaves the prediction intact. No MEVA event form or
  numeric 0–5 severity field is wired into this editor.

**Smallest change:** add a validated labeled-media import path that groups COCO images by
`clip-analysis.json` and creates one video item per excerpt, using the existing video/still
frame mapping and detector cycles. Store the full `scene_analysis` and `events` maps in the
existing clip-scoped prediction.

Extend the video editor and its immutable analysis-edit
path with the 12 scene fields, explicit 0–5 severity, and an event list with type, time span,
actors and evidence frames. Map or confirm actor IDs during review; never assume the MEVA IDs
identify the same tracks as Falcon. Keep the existing five-field form for legacy metadata.
The existing JSON maps suffice for import and editing; a schema migration would only be needed
if events must be indexed and queried as first-class records.
