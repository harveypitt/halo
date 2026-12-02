import base64
import io
import subprocess

from PIL import Image


def image_block(data, mime="image/png"):
    return {"type": "image", "mimeType": mime, "data": base64.b64encode(data).decode("ascii")}


def frame_overlay(path, items):
    filters = []
    for item in items:
        x, y, right, bottom = item["box"]
        colors = {"pending": "yellow", "accepted": "lime", "rejected": "red"}
        color = colors[item["status"]]
        filters.extend(
            (
                f"drawbox=x=iw*{x}:y=ih*{y}:w=iw*{right - x}:h=ih*{bottom - y}:color={color}:t=3",
                f"drawtext=text={int(item['id'])}:x=w*{x}:y=h*{y}:fontsize=20:fontcolor={color}:"
                "box=1:boxcolor=black@0.7",
            )
        )
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", path]
    if filters:
        command.extend(("-vf", ",".join(filters)))
    return subprocess.check_output(
        [*command, "-frames:v", "1", "-threads", "1", "-f", "image2pipe", "-c:v", "png", "-"]
    )


def crop_strip(frames, items):
    tiles = []
    for item in items:
        with Image.open(frames[item["frame"]]) as image:
            x, y, right, bottom = item["box"]
            bounds = (
                int(x * image.width),
                int(y * image.height),
                max(int(x * image.width) + 1, round(right * image.width)),
                max(int(y * image.height) + 1, round(bottom * image.height)),
            )
            tile = image.crop(bounds).convert("RGB")
            tile.thumbnail((160, 160))
            tiles.append(tile)
    columns = min(len(tiles), 6)
    strip = Image.new("RGB", (columns * 160, ((len(tiles) + columns - 1) // columns) * 160))
    for i, tile in enumerate(tiles):
        strip.paste(tile, ((i % columns) * 160, (i // columns) * 160))
    output = io.BytesIO()
    strip.save(output, format="PNG")
    return output.getvalue()
