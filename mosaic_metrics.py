from __future__ import annotations


def compute_piece_count(width_pieces: int, height_pieces: int) -> int:
    """
    Total tile count, since 1 pixel = 1 tile.
    """
    return int(width_pieces) * int(height_pieces)


def compute_physical_dimensions(width_pieces: int, height_pieces: int, stud_mm: float = 8.0) -> dict:
    """
    Compute physical mosaic dimensions in mm / cm | in / ft.
    """
    width_mm = float(width_pieces) * float(stud_mm)
    height_mm = float(height_pieces) * float(stud_mm)

    width_cm = width_mm / 10.0
    height_cm = height_mm / 10.0

    width_in = width_mm / 25.4
    height_in = height_mm / 25.4

    width_ft = width_in / 12.0
    height_ft = height_in / 12.0

    return {
        "width_mm": width_mm,
        "width_cm": width_cm,
        "width_in": width_in,
        "width_ft": width_ft,
        "height_mm": height_mm,
        "height_cm": height_cm,
        "height_in": height_in,
        "height_ft": height_ft,
    }