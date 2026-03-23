from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class LegoColor:
    """
    Visual LEGO color used during image matching.
    """
    color_name: str
    rgb: tuple[int, int, int]
    is_transparent: bool
    default_element_id: str | None = None


@dataclass(frozen=True)
class LegoElement:
    """
    Physical inventory element that can satisfy a matched visual color.
    """
    element_id: str
    color_name: str
    part_name: str
    is_transparent: bool
    price_each: float | None = None


@dataclass
class LegoPalette:
    """
    Container for visual colors and physical element mappings.
    """
    colors: list[LegoColor]
    elements: list[LegoElement]
    elements_by_color: dict[str, list[LegoElement]]
    elements_by_id: dict[str, LegoElement]

    def solid_colors(self) -> list[LegoColor]:
        return [color for color in self.colors if not color.is_transparent]


REQUIRED_VISUAL_COLUMNS = {
    "color_name",
    "r",
    "g",
    "b",
    "is_transparent",
    "default_element_id",
}

REQUIRED_ELEMENT_COLUMNS = {
    "element_id",
    "color_name",
    "part_name",
    "is_transparent",
}


def _normalize_bool(value: object) -> bool:
    """
    Convert common boolean-like values into True/False.
    """
    if isinstance(value, bool):
        return value

    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False

    raise ValueError(f"Cannot interpret boolean value: {value!r}")


def _validate_columns(df: pd.DataFrame, required: set[str], path: str | Path) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")


def _validate_rgb_triplet(r: int, g: int, b: int, color_name: str) -> tuple[int, int, int]:
    rgb = (int(r), int(g), int(b))
    for channel in rgb:
        if not 0 <= channel <= 255:
            raise ValueError(
                f"RGB values for {color_name!r} must be between 0 and 255. Got {rgb}."
            )
    return rgb


def load_visual_palette_csv(
    csv_path: str | Path,
    include_transparent: bool = False,
) -> list[LegoColor]:
    df = pd.read_csv(csv_path)
    _validate_columns(df, REQUIRED_VISUAL_COLUMNS, csv_path)

    colors: list[LegoColor] = []
    seen_names: set[str] = set()

    for _, row in df.iterrows():
        color_name = str(row["color_name"]).strip()

        if color_name in seen_names:
            raise ValueError(f"Duplicate color_name found in {csv_path}: {color_name!r}")
        seen_names.add(color_name)

        is_transparent = _normalize_bool(row["is_transparent"])
        if is_transparent and not include_transparent:
            continue

        rgb = _validate_rgb_triplet(row["r"], row["g"], row["b"], color_name)

        default_element_id = None
        if not pd.isna(row["default_element_id"]):
            default_element_id = str(row["default_element_id"]).strip()

        colors.append(
            LegoColor(
                color_name=color_name,
                rgb=rgb,
                is_transparent=is_transparent,
                default_element_id=default_element_id,
            )
        )

    if not colors:
        raise ValueError("No colors were loaded from the visual palette.")

    return colors


def load_element_mapping_csv(
    csv_path: str | Path,
    include_transparent: bool = False,
) -> list[LegoElement]:
    df = pd.read_csv(csv_path)
    _validate_columns(df, REQUIRED_ELEMENT_COLUMNS, csv_path)

    elements: list[LegoElement] = []
    seen_ids: set[str] = set()

    has_price_each = "price_each" in df.columns

    for _, row in df.iterrows():
        element_id = str(row["element_id"]).strip()

        if element_id in seen_ids:
            raise ValueError(f"Duplicate element_id found in {csv_path}: {element_id!r}")
        seen_ids.add(element_id)

        is_transparent = _normalize_bool(row["is_transparent"])
        if is_transparent and not include_transparent:
            continue

        price_each = None
        if has_price_each and not pd.isna(row["price_each"]):
            price_each = float(row["price_each"])

        elements.append(
            LegoElement(
                element_id=element_id,
                color_name=str(row["color_name"]).strip(),
                part_name=str(row["part_name"]).strip(),
                is_transparent=is_transparent,
                price_each=price_each,
            )
        )

    return elements


def build_lego_palette(
    visual_palette_csv: str | Path,
    element_mapping_csv: str | Path,
    include_transparent: bool = False,
) -> LegoPalette:
    colors = load_visual_palette_csv(
        visual_palette_csv,
        include_transparent=include_transparent,
    )
    elements = load_element_mapping_csv(
        element_mapping_csv,
        include_transparent=include_transparent,
    )

    color_names = {color.color_name for color in colors}
    mapped_names = {element.color_name for element in elements}

    missing_in_elements = sorted(color_names - mapped_names)
    if missing_in_elements:
        raise ValueError(
            "These visual colors are missing from the element mapping CSV: "
            + ", ".join(missing_in_elements)
        )

    missing_in_palette = sorted(mapped_names - color_names)
    if missing_in_palette:
        raise ValueError(
            "These mapped element colors are missing from the visual palette CSV: "
            + ", ".join(missing_in_palette)
        )

    elements_by_color: dict[str, list[LegoElement]] = {}
    elements_by_id: dict[str, LegoElement] = {}

    for element in elements:
        elements_by_color.setdefault(element.color_name, []).append(element)
        elements_by_id[element.element_id] = element

    return LegoPalette(
        colors=colors,
        elements=elements,
        elements_by_color=elements_by_color,
        elements_by_id=elements_by_id,
    )


def palette_rgb_array(colors: Iterable[LegoColor]) -> list[tuple[int, int, int]]:
    return [color.rgb for color in colors]