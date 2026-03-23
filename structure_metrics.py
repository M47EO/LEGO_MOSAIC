from __future__ import annotations

from pathlib import Path

import pandas as pd


def snap_to_multiple(value: float, multiple: int = 16) -> int:
    """
    Snap a numeric value to the nearest multiple.
    Minimum returned value is 'multiple'.
    """
    snapped = int(multiple * round(float(value) / multiple))
    return max(multiple, snapped)


def compute_structural_target_size(
    original_width: int,
    original_height: int,
    target_width: int | None = None,
    target_height: int | None = None,
    multiple: int = 16,
) -> tuple[int, int]:
    """
    Exactly one of target_width or target_height must be provided.
    The provided dimension must be a multiple of 'multiple'.
    The other dimension is computed from aspect ratio and snapped.
    """
    if (target_width is None and target_height is None) or (
        target_width is not None and target_height is not None
    ):
        raise ValueError("Exactly one of target_width or target_height must be provided.")

    if original_width <= 0 or original_height <= 0:
        raise ValueError("Original image dimensions must be positive.")

    if target_width is not None:
        if target_width <= 0 or target_width % multiple != 0:
            raise ValueError(f"target_width must be a positive multiple of {multiple}.")
        raw_height = target_width * original_height / original_width
        final_width = target_width
        final_height = snap_to_multiple(raw_height, multiple)

    else:
        if target_height <= 0 or target_height % multiple != 0:
            raise ValueError(f"target_height must be a positive multiple of {multiple}.")
        raw_width = target_height * original_width / original_height
        final_height = target_height
        final_width = snap_to_multiple(raw_width, multiple)

    return final_width, final_height


def compute_structure_summary(
    final_width: int,
    final_height: int,
    baseplate_size: int = 16,
    pegs_per_shared_face: int = 3,
    baseplate_price_each: float = 0.0,
    peg_price_each: float = 0.0,
) -> dict:
    """
    Compute structure layout, peg count, and structure cost.
    """
    if final_width % baseplate_size != 0 or final_height % baseplate_size != 0:
        raise ValueError(
            f"Final width and height must both be multiples of {baseplate_size}."
        )

    baseplates_wide = final_width // baseplate_size
    baseplates_high = final_height // baseplate_size
    baseplate_count = baseplates_wide * baseplates_high

    horizontal_shared_faces = max(0, (baseplates_wide - 1) * baseplates_high)
    vertical_shared_faces = max(0, (baseplates_high - 1) * baseplates_wide)
    total_shared_faces = horizontal_shared_faces + vertical_shared_faces

    peg_count = total_shared_faces * pegs_per_shared_face

    estimated_baseplate_cost = round(baseplate_count * float(baseplate_price_each), 4)
    estimated_peg_cost = round(peg_count * float(peg_price_each), 4)

    return {
        "final_width_pieces": final_width,
        "final_height_pieces": final_height,
        "baseplate_size": baseplate_size,
        "baseplates_wide": baseplates_wide,
        "baseplates_high": baseplates_high,
        "baseplate_count": baseplate_count,
        "horizontal_shared_faces": horizontal_shared_faces,
        "vertical_shared_faces": vertical_shared_faces,
        "total_shared_faces": total_shared_faces,
        "pegs_per_shared_face": pegs_per_shared_face,
        "peg_count": peg_count,
        "baseplate_price_each": float(baseplate_price_each),
        "peg_price_each": float(peg_price_each),
        "estimated_baseplate_cost": estimated_baseplate_cost,
        "estimated_peg_cost": estimated_peg_cost,
    }


def save_structure_summary_csv(csv_path: str | Path, structure_summary: dict) -> pd.DataFrame:
    """
    Save structure summary as a metric/value CSV.
    """
    df = pd.DataFrame(
        [{"metric": key, "value": value} for key, value in structure_summary.items()]
    )
    df.to_csv(csv_path, index=False)
    return df