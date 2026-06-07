from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable


N_CLASSES = 200
N_RAW_ATTRIBUTES = 312

# Zero-based indices copied from the original CBM CUB preprocessing comment.
# The original project names this processed split class_attr_data_10.
CBM_112_ATTRIBUTE_INDICES = [
    1,
    4,
    6,
    7,
    10,
    14,
    15,
    20,
    21,
    23,
    25,
    29,
    30,
    35,
    36,
    38,
    40,
    44,
    45,
    50,
    51,
    53,
    54,
    56,
    57,
    59,
    63,
    64,
    69,
    70,
    72,
    75,
    80,
    84,
    90,
    91,
    93,
    99,
    101,
    106,
    110,
    111,
    116,
    117,
    119,
    125,
    126,
    131,
    132,
    134,
    145,
    149,
    151,
    152,
    153,
    157,
    158,
    163,
    164,
    168,
    172,
    178,
    179,
    181,
    183,
    187,
    188,
    193,
    194,
    196,
    198,
    202,
    203,
    208,
    209,
    211,
    212,
    213,
    218,
    220,
    221,
    225,
    235,
    236,
    238,
    239,
    240,
    242,
    243,
    244,
    249,
    253,
    254,
    259,
    260,
    262,
    268,
    274,
    277,
    283,
    289,
    292,
    293,
    294,
    298,
    299,
    304,
    305,
    308,
    309,
    310,
    311,
]


@dataclass(frozen=True)
class BoundingBox:
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class PartLocation:
    x: float
    y: float
    visible: bool


@dataclass(frozen=True)
class CubRecord:
    image_id: int
    image_path: Path
    relative_image_path: str
    class_id: int
    class_name: str
    is_train: bool
    concepts: tuple[int, ...]
    bbox: BoundingBox
    parts: dict[int, PartLocation]


@dataclass(frozen=True)
class CubMetadata:
    root: Path
    records: tuple[CubRecord, ...]
    attribute_indices: tuple[int, ...]
    attribute_names: tuple[str, ...]
    part_names: dict[int, str]
    class_names: dict[int, str]
    class_concepts: dict[int, tuple[int, ...]]

    @property
    def train_records(self) -> tuple[CubRecord, ...]:
        return tuple(record for record in self.records if record.is_train)

    @property
    def test_records(self) -> tuple[CubRecord, ...]:
        return tuple(record for record in self.records if not record.is_train)


def resolve_cub_root(data_root: str | Path) -> Path:
    root = Path(data_root).expanduser().resolve()
    if (root / "images.txt").is_file() and (root / "images").is_dir():
        return root
    nested = root / "CUB_200_2011"
    if (nested / "images.txt").is_file() and (nested / "images").is_dir():
        return nested.resolve()
    raise FileNotFoundError(
        f"Could not find CUB_200_2011 metadata under {root}. "
        "Expected images.txt and images/."
    )


def _read_id_to_text(path: Path) -> dict[int, str]:
    out: dict[int, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            idx, text = line.rstrip("\n").split(maxsplit=1)
            out[int(idx)] = text
    return out


def _read_id_to_int(path: Path) -> dict[int, int]:
    out: dict[int, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            left, right = line.split()
            out[int(left)] = int(right)
    return out


def _read_bounding_boxes(path: Path) -> dict[int, BoundingBox]:
    boxes: dict[int, BoundingBox] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            image_id, x, y, width, height = line.split()
            boxes[int(image_id)] = BoundingBox(
                float(x), float(y), float(width), float(height)
            )
    return boxes


def _read_part_locations(path: Path) -> dict[int, dict[int, PartLocation]]:
    locations: dict[int, dict[int, PartLocation]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            image_id, part_id, x, y, visible = line.split()
            image_key = int(image_id)
            locations.setdefault(image_key, {})[int(part_id)] = PartLocation(
                float(x), float(y), bool(int(visible))
            )
    return locations


def _attribute_name_path(root: Path) -> Path:
    candidates = [root / "attributes.txt", root.parent / "attributes.txt"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Could not find attributes.txt next to CUB root or inside it."
    )


def _iter_image_attributes(root: Path) -> Iterable[tuple[int, int, int, int]]:
    path = root / "attributes" / "image_attribute_labels.txt"
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            image_id, attr_id, present, certainty, *_ = line.split()
            yield int(image_id), int(attr_id) - 1, int(present), int(certainty)


def compute_class_concepts(
    image_to_class: dict[int, int],
    image_to_split: dict[int, int],
    root: Path,
    attribute_indices: tuple[int, ...],
) -> dict[int, tuple[int, ...]]:
    attr_to_pos = {attr_idx: pos for pos, attr_idx in enumerate(attribute_indices)}
    counts = [
        [[0, 0] for _ in range(len(attribute_indices))]
        for _ in range(N_CLASSES)
    ]

    for image_id, attr_idx, present, certainty in _iter_image_attributes(root):
        if attr_idx not in attr_to_pos:
            continue
        if image_to_split[image_id] != 1:
            continue
        if present == 0 and certainty == 1:
            continue
        class_idx = image_to_class[image_id]
        concept_pos = attr_to_pos[attr_idx]
        counts[class_idx][concept_pos][present] += 1

    class_concepts: dict[int, tuple[int, ...]] = {}
    for class_idx in range(N_CLASSES):
        labels = []
        for zero_count, one_count in counts[class_idx]:
            labels.append(1 if one_count >= zero_count else 0)
        class_concepts[class_idx] = tuple(labels)
    return class_concepts


def compute_cbm_min_count_indices(root: Path, min_class_count: int = 10) -> tuple[int, ...]:
    image_to_class = {
        image_id: class_id - 1
        for image_id, class_id in _read_id_to_int(root / "image_class_labels.txt").items()
    }
    image_to_split = _read_id_to_int(root / "train_test_split.txt")
    counts = [[[0, 0] for _ in range(N_RAW_ATTRIBUTES)] for _ in range(N_CLASSES)]

    for image_id, attr_idx, present, certainty in _iter_image_attributes(root):
        if image_to_split[image_id] != 1:
            continue
        if present == 0 and certainty == 1:
            continue
        counts[image_to_class[image_id]][attr_idx][present] += 1

    kept = []
    for attr_idx in range(N_RAW_ATTRIBUTES):
        present_classes = 0
        for class_idx in range(N_CLASSES):
            zero_count, one_count = counts[class_idx][attr_idx]
            if one_count >= zero_count:
                present_classes += 1
        if present_classes >= min_class_count:
            kept.append(attr_idx)
    return tuple(kept)


def load_cub_metadata(
    data_root: str | Path,
    attribute_indices: Iterable[int] = CBM_112_ATTRIBUTE_INDICES,
) -> CubMetadata:
    root = resolve_cub_root(data_root)
    image_paths = _read_id_to_text(root / "images.txt")
    image_to_class = {
        image_id: class_id - 1
        for image_id, class_id in _read_id_to_int(root / "image_class_labels.txt").items()
    }
    image_to_split = _read_id_to_int(root / "train_test_split.txt")
    bboxes = _read_bounding_boxes(root / "bounding_boxes.txt")
    part_names = _read_id_to_text(root / "parts" / "parts.txt")
    part_locations = _read_part_locations(root / "parts" / "part_locs.txt")
    class_names = {
        class_id - 1: name
        for class_id, name in _read_id_to_text(root / "classes.txt").items()
    }

    attr_indices = tuple(attribute_indices)
    raw_attr_names = _read_id_to_text(_attribute_name_path(root))
    attr_names = tuple(raw_attr_names[idx + 1] for idx in attr_indices)
    class_concepts = compute_class_concepts(
        image_to_class, image_to_split, root, attr_indices
    )

    records = []
    for image_id in sorted(image_paths):
        class_idx = image_to_class[image_id]
        rel_path = image_paths[image_id]
        records.append(
            CubRecord(
                image_id=image_id,
                image_path=root / "images" / rel_path,
                relative_image_path=rel_path,
                class_id=class_idx,
                class_name=class_names[class_idx],
                is_train=bool(image_to_split[image_id]),
                concepts=class_concepts[class_idx],
                bbox=bboxes[image_id],
                parts=part_locations.get(image_id, {}),
            )
        )

    return CubMetadata(
        root=root,
        records=tuple(records),
        attribute_indices=attr_indices,
        attribute_names=attr_names,
        part_names=part_names,
        class_names=class_names,
        class_concepts=class_concepts,
    )


class CubImageDataset:
    def __init__(
        self,
        metadata: CubMetadata,
        split: str,
        transform: Callable | None = None,
    ) -> None:
        if split not in {"train", "test", "all"}:
            raise ValueError("split must be one of: train, test, all")
        self.metadata = metadata
        self.split = split
        self.transform = transform
        if split == "train":
            self.records = metadata.train_records
        elif split == "test":
            self.records = metadata.test_records
        else:
            self.records = metadata.records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError("Pillow is required to load images.") from exc

        image = Image.open(record.image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return {
            "image": image,
            "image_id": record.image_id,
            "class_id": record.class_id,
            "concepts": record.concepts,
            "bbox": record.bbox,
            "parts": record.parts,
            "path": record.image_path,
        }


def sanity_report(data_root: str | Path) -> str:
    metadata = load_cub_metadata(data_root)
    computed_indices = compute_cbm_min_count_indices(metadata.root)
    sample = metadata.records[0]
    visible_parts = {
        metadata.part_names[part_id]: location
        for part_id, location in sample.parts.items()
        if location.visible
    }
    first_part_name, first_part_location = next(iter(visible_parts.items()))

    lines = [
        f"root={metadata.root}",
        f"num_images={len(metadata.records)}",
        f"num_train={len(metadata.train_records)}",
        f"num_test={len(metadata.test_records)}",
        f"num_classes={len(metadata.class_names)}",
        f"num_standard_concepts={len(metadata.attribute_indices)}",
        f"num_computed_min_count_concepts={len(computed_indices)}",
        f"first_image_id={sample.image_id}",
        f"first_class={sample.class_id}:{sample.class_name}",
        f"first_bbox=({sample.bbox.x:.1f}, {sample.bbox.y:.1f}, {sample.bbox.width:.1f}, {sample.bbox.height:.1f})",
        f"first_visible_part={first_part_name}:({first_part_location.x:.1f}, {first_part_location.y:.1f})",
        f"first_concept_names={list(metadata.attribute_names[:5])}",
        f"first_concept_values={list(sample.concepts[:5])}",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="CUB metadata sanity check")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("C:/Users/USER/Desktop/DATA/CUB_200_2011"),
    )
    args = parser.parse_args()
    print(sanity_report(args.data_root))


if __name__ == "__main__":
    main()
