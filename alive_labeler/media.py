import base64
import io
import math
import mimetypes
import subprocess

from PIL import Image


def image_block(data, mime="image/png"):
    return {"type": "image", "mimeType": mime, "data": base64.b64encode(data).decode("ascii")}


def keyframe_image(path, max_pixels=None):
    mime = mimetypes.guess_type(path)[0] or "image/png"
    if max_pixels is not None:
        with Image.open(path) as image:
            width, height = image.size
            factor = 32
            if math.ceil(width / factor) * math.ceil(height / factor) * factor**2 > max_pixels:
                scale = min(1.0, math.sqrt(max_pixels / (width * height)))
                size = tuple(max(factor, int(length * scale // factor) * factor) for length in image.size)
                resized = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
                output = io.BytesIO()
                resized.save(output, format="JPEG", quality=90)
                return image_block(output.getvalue(), "image/jpeg")
    return image_block(path.read_bytes(), mime)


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
