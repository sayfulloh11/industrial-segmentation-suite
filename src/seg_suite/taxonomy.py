"""Segmentation taxonomy: classes, ids and display colours."""

from __future__ import annotations

CLASS_NAMES: tuple[str, ...] = ("background", "crack", "corrosion", "pole", "hazard_zone")
NUM_CLASSES: int = len(CLASS_NAMES)
CLASS_IDS: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

# RGB colours used for mask visualisation / overlays.
CLASS_COLORS_RGB: dict[int, tuple[int, int, int]] = {
    0: (24, 27, 34),     # background - near black
    1: (0, 220, 255),    # crack      - cyan
    2: (255, 140, 0),    # corrosion  - orange
    3: (170, 120, 255),  # pole       - violet
    4: (255, 225, 0),    # hazard zone- yellow
}


def class_name(class_id: int) -> str:
    if not 0 <= class_id < NUM_CLASSES:
        raise ValueError(f"unknown class_id {class_id}; expected 0..{NUM_CLASSES - 1}")
    return CLASS_NAMES[class_id]
