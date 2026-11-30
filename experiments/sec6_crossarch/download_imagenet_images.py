#!/usr/bin/env python3
"""Materialize only the ImageNet images of the image-model effect bank from the pinned HF dataset."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from timm.data import ImageNetInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from functional_correspondence.experiments.image_datasets import (
    D1A_V2_CLASS_IDS,
    D1A_V2_DATASET_REPOSITORY,
    D1A_V2_DATASET_REVISION,
    select_d1a_v2_items,
)


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def materialize(output_root: Path) -> None:
    info = ImageNetInfo()
    index_to_wnid = tuple(info.index_to_label_name(index) for index in range(info.num_classes()))
    if len(index_to_wnid) != 1000 or not set(D1A_V2_CLASS_IDS) <= set(index_to_wnid):
        raise RuntimeError(
            "canonical timm ImageNet WNID registry does not contain the frozen panel"
        )

    snapshot = Path(
        snapshot_download(
            repo_id=D1A_V2_DATASET_REPOSITORY,
            repo_type="dataset",
            revision=D1A_V2_DATASET_REVISION,
            allow_patterns=("data/validation-*.parquet",),
        )
    )
    shards = tuple(sorted((snapshot / "data").glob("validation-*.parquet")))
    if len(shards) != 14:
        raise RuntimeError("pinned ImageNet validation parent must contain 14 Parquet shards")

    wanted_labels = {
        index for index, wnid in enumerate(index_to_wnid) if wnid in D1A_V2_CLASS_IDS
    }
    inventory: dict[str, list[str]] = {wnid: [] for wnid in index_to_wnid}
    locations: dict[str, tuple[Path, int, int]] = {}
    for shard in shards:
        parquet = pq.ParquetFile(shard)
        for row_group in range(parquet.num_row_groups):
            rows = parquet.read_row_group(row_group, columns=("image.path", "label")).to_pylist()
            for row_index, row in enumerate(rows):
                label = int(row["label"])
                if label not in wanted_labels:
                    continue
                wnid = index_to_wnid[label]
                filename = Path(row["image"]["path"]).name
                item_id = f"val/{wnid}/{filename}"
                inventory[wnid].append(item_id)
                locations[item_id] = (shard, row_group, row_index)

    manifest = select_d1a_v2_items(inventory)
    selected = {row.item_id for row in manifest}
    grouped: dict[tuple[Path, int], dict[int, str]] = defaultdict(dict)
    for item_id in selected:
        shard, row_group, row_index = locations[item_id]
        grouped[(shard, row_group)][row_index] = item_id

    for (shard, row_group), selected_rows in grouped.items():
        rows = pq.ParquetFile(shard).read_row_group(row_group, columns=("image",)).to_pylist()
        for row_index, item_id in selected_rows.items():
            payload = rows[row_index]["image"]["bytes"]
            if not isinstance(payload, bytes) or not payload:
                raise RuntimeError(f"missing image bytes for {item_id}")
            destination = output_root / item_id
            if destination.is_file() and destination.read_bytes() == payload:
                continue
            _atomic_bytes(destination, payload)

    registry = {
        str(index): [wnid, info.index_to_description(index)]
        for index, wnid in enumerate(index_to_wnid)
    }
    _atomic_bytes(
        output_root / "imagenet_class_index.json",
        (json.dumps(registry, sort_keys=True, separators=(",", ":")) + "\n").encode(),
    )
    print(f"D1a ImageNet materialized: {len(selected)} images at {output_root}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path)
    arguments = parser.parse_args()
    materialize(arguments.output_root.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
