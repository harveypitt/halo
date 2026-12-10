import argparse
import json
import shutil
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import yaml

from alive_labeler.taxonomy import ACTIVITIES

ANNOTATION_REVISION = "421841a75577b697c314e952e585aecbb1b99e17"
ANNOTATIONS = (
    f"https://gitlab.kitware.com/meva/meva-data-repo/-/raw/{ANNOTATION_REVISION}/annotation/DIVA-phase-2/MEVA/kitware"
)
VIDEOS = "https://mevadata-public-01.s3.amazonaws.com/drops-123-r13"
CLASSES = {
    "person": "A visible human.",
    "vehicle": "A motor vehicle, such as a car, truck, bus or motorcycle.",
    "bike": "A bicycle or similar small foot-powered vehicle, such as a scooter or skateboard.",
}
KPF_CLASSES = {"person": "person", "vehicle": "vehicle", "bicycle": "bike"}


@dataclass(frozen=True)
class Source:
    id: str
    first_frame: int | None = None

    @property
    def key(self) -> str:
        date, _, end, *_ = self.id.split(".")
        return f"{date}/{end[:2]}/{self.id}"


PILOT = (
    Source("2018-03-07.16-55-06.17-00-06.school.G336", 4470),
    Source("2018-03-07.17-35-06.17-40-06.school.G339", 1380),
    Source("2018-03-07.16-55-00.17-00-00.admin.G329", 1785),
    Source("2018-03-07.16-55-00.17-00-00.school.G421", 8495),
    Source("2018-03-07.17-05-01.17-10-01.school.G420", 0),
)


def download(url: str, path: Path) -> None:
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    try:
        with urlopen(url, timeout=120) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def video_dimensions(video: Path) -> tuple[int, int]:
    stream = video_stream(video)
    return stream["width"], stream["height"]


def video_stream(video: Path) -> dict:
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_frames",
            "-of",
            "json",
            video,
        ],
        text=True,
    )
    (stream,) = json.loads(result)["streams"]
    return stream


def extract_keyframes(video: Path, dest: Path, start: int, stride: int, count: int) -> list[Path]:
    last = start + (count - 1) * stride
    select = f"select='between(n,{start},{last})*not(mod(n-{start},{stride}))'"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as directory:
        temporary = Path(directory)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-noautorotate",
                "-i",
                video,
                "-map",
                "0:v:0",
                "-vf",
                select,
                "-vsync",
                "0",
                "-frames:v",
                str(count),
                "-q:v",
                "2",
                "-threads",
                "1",
                "-start_number",
                "0",
                temporary / "%06d.jpg",
            ],
            check=True,
        )
        frames = sorted(temporary.glob("*.jpg"))
        if len(frames) != count:
            raise ValueError(f"{video.name}: requested {count} keyframes, decoded {len(frames)}")
        dest.mkdir(exist_ok=True)
        return [frame.replace(dest / frame.name) for frame in frames]


def _packets(path: Path, kind: str):
    with path.open() as file:
        for packet in yaml.safe_load(file) or ():
            if kind in packet:
                yield packet[kind]


def load_tracks(types: Path, geometry: Path, source_frames: range, width: int, height: int) -> list[dict]:
    labels = {}
    for row in _packets(types, "types"):
        label = KPF_CLASSES.get(max(row["cset3"], key=row["cset3"].get))
        if label is not None:
            labels[row["id1"]] = label
    frame_index = {frame: index for index, frame in enumerate(source_frames)}
    tracks = defaultdict(dict)
    for row in _packets(geometry, "geom"):
        track, frame = row["id1"], row["ts0"]
        if track not in labels or frame not in frame_index:
            continue
        x0, y0, x1, y1 = (float(value) for value in row["g0"].split())
        box = [min(1.0, max(0.0, value)) for value in (x0 / width, y0 / height, x1 / width, y1 / height)]
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        index = frame_index[frame]
        if index in tracks[track] and tracks[track][index] != box:
            raise ValueError(f"{geometry.name}: conflicting boxes for {track} at frame {frame}")
        tracks[track][index] = box
    return [
        {
            "id": str(track),
            "class": labels[track],
            "boxes": [{"frame": frame, "box": box} for frame, box in sorted(boxes.items())],
        }
        for track, boxes in sorted(tracks.items())
    ]


def load_events(path: Path, source_frames: range) -> list[dict]:
    events = []
    for row in _packets(path, "act"):
        label = max(row["act2"], key=row["act2"].get)
        if label not in ACTIVITIES:
            continue
        windows = [span["tsr0"] for span in row["timespan"]]
        evidence = [
            index for index, frame in enumerate(source_frames) if any(start <= frame <= end for start, end in windows)
        ]
        if evidence:
            events.append(
                {
                    "id": str(row["id2"]),
                    "type": label,
                    "source_windows": windows,
                    "actor_track_ids": [str(actor["id1"]) for actor in row["actors"]],
                    "evidence_frames": evidence,
                }
            )
    return events


def activity_anchor(path: Path, stride: int, count: int) -> int:
    windows = [
        span["tsr0"]
        for row in _packets(path, "act")
        if max(row["act2"], key=row["act2"].get) in ACTIVITIES
        for span in row["timespan"]
    ]
    if not windows:
        return 0
    start, end = min(windows)
    return max(0, (start + end - stride * (count - 1)) // 2)


def prepare_pilot(output: Path, stride: int = 15, count: int = 8, *, sources=PILOT) -> Path:
    if stride < 1 or count < 1:
        raise ValueError("stride and keyframe count must be positive")
    dataset = {
        "schema_version": 1,
        "attribution": {
            "dataset": "Multiview Extended Video with Activities (MEVA)",
            "creators": "Kitware Inc. and the Intelligence Advanced Research Projects Activity (IARPA)",
            "license": "https://creativecommons.org/licenses/by/4.0/",
            "changes": "Selected keyframes and activity evidence; remapped classes and normalized boxes.",
        },
        "classes": CLASSES,
        "clips": [],
    }
    for clip in sources:
        cache = output / "sources" / clip.id
        urls = {
            "video": f"{VIDEOS}/{clip.key}.r13.avi",
            "types": f"{ANNOTATIONS}/{clip.key}.types.yml",
            "geometry": f"{ANNOTATIONS}/{clip.key}.geom.yml",
            "activities": f"{ANNOTATIONS}/{clip.key}.activities.yml",
        }
        video, types, geometry, activities = (
            cache / name for name in ("video.avi", "types.yml", "geom.yml", "activities.yml")
        )
        for url, path in zip(urls.values(), (video, types, geometry, activities), strict=True):
            download(url, path)
        stream = video_stream(video)
        width, height = stream["width"], stream["height"]
        fps = Fraction(stream["avg_frame_rate"])
        first = clip.first_frame
        if first is None:
            first = activity_anchor(activities, stride, count)
            if stream.get("nb_frames", "").isdigit():
                first = min(first, max(0, int(stream["nb_frames"]) - 1 - stride * (count - 1)))
        indices = range(first, first + stride * count, stride)
        dest = output / "keyframes" / clip.id / f"{first}-{stride}-{count}"
        frames = extract_keyframes(video, dest, first, stride, count)
        dataset["clips"].append(
            {
                "id": clip.id,
                "source": {"dataset": "MEVA KF1", "annotation_revision": ANNOTATION_REVISION, **urls},
                "width": width,
                "height": height,
                "frames": [
                    {
                        "file": path.relative_to(output).as_posix(),
                        "source_frame": frame,
                        "time_s": float((frame - first) / fps),
                    }
                    for frame, path in zip(indices, frames, strict=True)
                ],
                "tracks": load_tracks(types, geometry, indices, width, height),
                "events": load_events(activities, indices),
            }
        )
    manifest = output / "clips.json"
    manifest.write_text(json.dumps(dataset, indent=2, allow_nan=False) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare five public MEVA KF1 clips")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--keyframes", type=int, default=8)
    parser.add_argument("--source-list", type=Path, help="Text file with one MEVA KF1 source ID per line")
    args = parser.parse_args()
    sources = PILOT
    if args.source_list:
        ids = args.source_list.read_text().split()
        if not ids or len(set(ids)) != len(ids):
            parser.error("--source-list must contain unique MEVA KF1 source IDs")
        sources = tuple(Source(clip) for clip in ids)
    print(prepare_pilot(args.output, args.stride, args.keyframes, sources=sources))  # noqa: T201


if __name__ == "__main__":
    main()
