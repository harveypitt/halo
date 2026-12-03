from functools import lru_cache

from PIL import Image

from alive_labeler.raw_benchmark import stitch
from alive_labeler.taxonomy import COCO_CATEGORIES
from alive_labeler.tile_sweep import regions, rtdetr_detector


def coco_detector():
    labels = {name: name for name in COCO_CATEGORIES.values()}
    predict = rtdetr_detector(True, labels)

    @lru_cache(maxsize=64)
    def infer(path):
        with Image.open(path) as source:
            image = source.convert("RGB")
        return tuple((region, predict(image.crop(region), 0)[0]) for region in regions(*image.size, 4)), image.size

    def detect(path, frame, classes):
        groups, (width, height) = infer(path)
        proposals = [
            (region, [{**row, "class": classes[row["class"]]} for row in rows if row["class"] in classes])
            for region, rows in groups
        ]
        return [
            {**row, "boxes": [{**row["boxes"][0], "frame": frame}]}
            for row in stitch(proposals, width, height, use_confidence=True)
        ]

    return detect
