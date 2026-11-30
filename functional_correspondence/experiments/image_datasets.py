"""Endpoint and bounded corpus identities for the image-model experiment (section 6.2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from functional_correspondence.inputs import derive_seed

D1ASide = Literal["base", "derivative"]

# The image effect bank uses 40 images per class: 4 mass, 24 role,
# 4 adjustment, and 8 held-out test images.
D1A_V2_ITEMS_PER_CLASS = 40
D1A_V2_SPLIT_PER_CLASS = {
    "D_mass": 4,
    "D_role": 24,
    "D_adj": 4,
    "D_test": 8,
}
D1A_V2_ITEM_LABEL = "d1a/v2/item-sample/{synset}"
D1A_V2_DATASET_REPOSITORY = "ILSVRC/imagenet-1k"
D1A_V2_DATASET_REVISION = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"

# Frozen hierarchy-contrastive primary panel.  Families are interpretive
# grouping metadata only; the 50 registered class-role coordinates remain
# orthogonal and are not smoothed by this hierarchy.
D1A_V2_CLASS_PANEL: tuple[tuple[str, str, str], ...] = (
    ("retrievers", "n02099267", "flat-coated retriever"),
    ("retrievers", "n02099429", "curly-coated retriever"),
    ("retrievers", "n02099601", "golden retriever"),
    ("retrievers", "n02099712", "Labrador retriever"),
    ("retrievers", "n02099849", "Chesapeake Bay retriever"),
    ("songbirds", "n01530575", "brambling"),
    ("songbirds", "n01531178", "goldfinch"),
    ("songbirds", "n01532829", "house finch"),
    ("songbirds", "n01534433", "junco"),
    ("songbirds", "n01537544", "indigo bunting"),
    ("beetles", "n02165105", "tiger beetle"),
    ("beetles", "n02167151", "ground beetle"),
    ("beetles", "n02168699", "long-horned beetle"),
    ("beetles", "n02169497", "leaf beetle"),
    ("beetles", "n02172182", "dung beetle"),
    ("sharks_and_rays", "n01484850", "great white shark"),
    ("sharks_and_rays", "n01491361", "tiger shark"),
    ("sharks_and_rays", "n01494475", "hammerhead"),
    ("sharks_and_rays", "n01496331", "electric ray"),
    ("sharks_and_rays", "n01498041", "stingray"),
    ("primates", "n02493793", "spider monkey"),
    ("primates", "n02494079", "squirrel monkey"),
    ("primates", "n02486261", "patas"),
    ("primates", "n02487347", "macaque"),
    ("primates", "n02488291", "langur"),
    ("road_vehicles", "n03769881", "minibus"),
    ("road_vehicles", "n04146614", "school bus"),
    ("road_vehicles", "n04487081", "trolleybus"),
    ("road_vehicles", "n02930766", "cab"),
    ("road_vehicles", "n03670208", "limousine"),
    ("instruments", "n02676566", "acoustic guitar"),
    ("instruments", "n03272010", "electric guitar"),
    ("instruments", "n04536866", "violin"),
    ("instruments", "n02992211", "cello"),
    ("instruments", "n03372029", "flute"),
    ("bottles", "n02823428", "beer bottle"),
    ("bottles", "n03937543", "pill bottle"),
    ("bottles", "n03983396", "pop bottle"),
    ("bottles", "n04557648", "water bottle"),
    ("bottles", "n04591713", "wine bottle"),
    ("seats", "n02791124", "barber chair"),
    ("seats", "n03376595", "folding chair"),
    ("seats", "n04099969", "rocking chair"),
    ("seats", "n04429376", "throne"),
    ("seats", "n04344873", "studio couch"),
    ("tools", "n03481172", "hammer"),
    ("tools", "n04154565", "screwdriver"),
    ("tools", "n03995372", "power drill"),
    ("tools", "n03000684", "chain saw"),
    ("tools", "n03498962", "hatchet"),
)
D1A_V2_CLASS_IDS = tuple(class_id for _, class_id, _ in D1A_V2_CLASS_PANEL)
D1A_V2_CLASS_FAMILY = {
    class_id: family for family, class_id, _ in D1A_V2_CLASS_PANEL
}
D1A_V2_CLASS_NAME = {
    class_id: class_name for _, class_id, class_name in D1A_V2_CLASS_PANEL
}


@dataclass(frozen=True, slots=True)
class D1AV2Item:
    class_id: str
    item_id: str
    split: str


@dataclass(frozen=True, slots=True)
class D1AV2Manifest:
    rows: tuple[D1AV2Item, ...]

    def __iter__(self):
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def ids(self, split: str) -> tuple[str, ...]:
        return tuple(row.item_id for row in self.rows if row.split == split)

    @property
    def class_id(self) -> tuple[str, ...]:
        return tuple(row.class_id for row in self.rows)

    @property
    def split(self) -> tuple[str, ...]:
        return tuple(row.split for row in self.rows)


def _raw_utf8_sorted(values: Sequence[str]) -> tuple[str, ...]:
    result = tuple(sorted(values, key=lambda value: value.encode("utf-8")))
    if any(not value for value in result) or len(set(result)) != len(result):
        raise ValueError("D1a v2 stable IDs must be unique nonempty strings")
    return result


def select_d1a_v2_items(
    inventory: Mapping[str, Sequence[str]], *, campaign_seed: int = 1701
) -> D1AV2Manifest:
    """Materialize the fixed hierarchy-contrastive image effect-bank panel."""

    class_ids = _raw_utf8_sorted(tuple(inventory))
    if len(class_ids) != 1000:
        raise ValueError("D1a v2 requires the canonical 1,000-class inventory")
    missing = tuple(class_id for class_id in D1A_V2_CLASS_IDS if class_id not in inventory)
    if missing:
        raise ValueError(f"D1a v2 inventory is missing frozen classes: {missing!r}")
    split_order = tuple(D1A_V2_SPLIT_PER_CLASS)
    rows: list[D1AV2Item] = []
    for class_id in D1A_V2_CLASS_IDS:
        item_ids = _raw_utf8_sorted(tuple(inventory[class_id]))
        if len(item_ids) < D1A_V2_ITEMS_PER_CLASS:
            raise ValueError(
                f"D1a v2 class {class_id!r} has fewer than "
                f"{D1A_V2_ITEMS_PER_CLASS} eligible images"
            )
        item_rng = np.random.Generator(
            np.random.PCG64(
                derive_seed(campaign_seed, D1A_V2_ITEM_LABEL.format(synset=class_id))
            )
        )
        selected_items = tuple(
            item_ids[int(index)]
            for index in item_rng.choice(
                len(item_ids), size=D1A_V2_ITEMS_PER_CLASS, replace=False
            )
        )
        cursor = 0
        for split in split_order:
            count = D1A_V2_SPLIT_PER_CLASS[split]
            rows.extend(
                D1AV2Item(class_id, item_id, split)
                for item_id in selected_items[cursor : cursor + count]
            )
            cursor += count
    return D1AV2Manifest(tuple(rows))


@dataclass(frozen=True, slots=True)
class D1AEndpointIdentity:
    repository: str
    revision: str


@dataclass(frozen=True, slots=True)
class D1APreprocessing:
    size: int
    interpolation: Literal["bicubic"]
    crop_pct: float
    crop_mode: Literal["center"]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


D1A_ENDPOINTS: dict[D1ASide, D1AEndpointIdentity] = {
    "base": D1AEndpointIdentity(
        repository="timm/deit3_base_patch16_224.fb_in22k_ft_in1k",
        revision="b5791d4983082b0c680da556954beb5b1962e85f",
    ),
    "derivative": D1AEndpointIdentity(
        repository="timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k",
        revision="a6a1eb2321b4f556fa0fa243fb777d47679f13c9",
    ),
}

D1A_PREPROCESSING: dict[D1ASide, D1APreprocessing] = {
    "base": D1APreprocessing(
        size=224,
        interpolation="bicubic",
        crop_pct=1.0,
        crop_mode="center",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
    "derivative": D1APreprocessing(
        size=224,
        interpolation="bicubic",
        crop_pct=0.9,
        crop_mode="center",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
}


__all__ = [
    "D1A_ENDPOINTS",
    "D1A_PREPROCESSING",
    "D1AEndpointIdentity",
    "D1APreprocessing",
    "D1ASide",
    "D1AV2Item",
    "D1AV2Manifest",
    "D1A_V2_CLASS_FAMILY",
    "D1A_V2_CLASS_IDS",
    "D1A_V2_CLASS_NAME",
    "D1A_V2_CLASS_PANEL",
    "D1A_V2_DATASET_REPOSITORY",
    "D1A_V2_DATASET_REVISION",
    "D1A_V2_ITEMS_PER_CLASS",
    "D1A_V2_SPLIT_PER_CLASS",
    "select_d1a_v2_items",
]
