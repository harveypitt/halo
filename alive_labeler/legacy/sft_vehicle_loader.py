import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoConfig, AutoProcessor

from halo.data.collators.vlm import VLMDataCollator
from halo.data.pipeline.vlm_rows import build_vlm_row_processor
from halo.data.sources.loading import load_datasets_auto
from halo.data.vlm_detection import is_vlm_run_across_ranks
from halo.data.vlm_render import apply_image_pixel_bounds


def check_dataset(root, hand_labels):
    dataset, preprocessed = load_datasets_auto(
        str(root / "dataset"),
        test_size=None,
        dataset_ratio=None,
        conversation_field="conversation",
        template_columns={"tools_field": "tools"},
    )
    model = "Qwen/Qwen3-VL-4B-Instruct"
    kwargs = {"revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17", "local_files_only": True}
    config = AutoConfig.from_pretrained(model, **kwargs)
    processor = AutoProcessor.from_pretrained(model, **kwargs)
    tokenizer = processor.tokenizer
    tokenizer.pad_token = "<|endoftext|>"
    apply_image_pixel_bounds(processor, None, 1048576)
    assert not preprocessed
    assert is_vlm_run_across_ranks(SimpleNamespace(conversation_field="conversation"), model, dataset, config=config)
    collator = VLMDataCollator(
        processor,
        tokenizer,
        max_length=8192,
        train_on_completions_only=True,
        response_prompt_template="<|im_start|>assistant\n",
        model_config=config,
    )
    process_row = build_vlm_row_processor("conversation", tools_field="tools")
    report = json.loads((root / "report.json").read_text())
    torch.set_num_threads(4)
    print(  # noqa: T201
        f"Halo selected VLM path for {len(dataset['train'])} train and {len(dataset['test'])} validation rows.",
        flush=True,
    )
    for split, ds in dataset.items():
        counts = Counter()
        tokens = Counter()
        for index, row in enumerate(ds):
            parsed = process_row(row)
            assert len(parsed["images"]) == 2, (split, index)
            for image in parsed["images"]:
                assert image.format == "JPEG", (split, index, image.format)
                image.load()
            assert json.loads(parsed["tools_json"]) == []
            kind = row["metadata"]["type"]
            text = collator._render(parsed["history"], parsed)
            count = len(tokenizer(text, add_special_tokens=False)["input_ids"])
            for image in parsed["images"]:
                patches = processor.image_processor.get_number_of_image_patches(image.height, image.width)
                count += patches // processor.image_processor.merge_size**2 - 1
            assert count <= 8192, (split, index, kind, count)
            tokens[count] += 1
            if counts[kind] == 0:
                batch = collator([parsed])
                scored = int((batch["labels"] != -100).sum())
                assert batch["input_ids"].shape[1] == count and batch["image_grid_thw"].shape == (2, 3) and scored > 0
                print(f"{split}/{kind}: {batch['input_ids'].shape[1]} tokens, {scored} scored", flush=True)  # noqa: T201
            counts[kind] += 1
        assert counts == report["validation" if split == "test" else "train"]["balanced"]
        print(  # noqa: T201
            f"{split}: decoded {2 * len(ds)} JPEGs from {len(ds)} rows, max={max(tokens)}, "
            f"mean={sum(k * v for k, v in tokens.items()) / len(ds):.1f} tokens.",
            flush=True,
        )

    hand = json.loads(hand_labels.read_text())
    holdout = {image["extra"]["clip"] for image in hand["images"]}
    groups = defaultdict(list)
    for i, meta in enumerate(dataset["test"].select_columns("metadata")["metadata"]):
        if meta["clip"] not in holdout:
            groups[meta["type"]].append(i)
    assert len(groups) == 6
    rng = random.Random(27)
    indices = sorted(
        i
        for kind, group in sorted(groups.items())
        for i in rng.sample(group, 22 if kind in ("keep", "fix_box") else 21)
    )
    assert len(indices) == 128
    (root / "eval-indices.json").write_text(json.dumps({"seed": 27, "validation_indices": indices}) + "\n")
    print(  # noqa: T201
        f"Selected {len(indices)} deterministic, type-stratified validation rows outside the hand-label clips.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("hand_labels", type=Path)
    args = parser.parse_args()
    check_dataset(args.root, args.hand_labels)


if __name__ == "__main__":
    main()
