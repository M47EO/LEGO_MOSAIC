from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from lego_palette import LegoPalette


@dataclass
class QuantizationResult:
    """
    Output of image quantization to the LEGO palette.
    """
    recolored_image: np.ndarray
    palette_index_map: np.ndarray
    matched_color_names: np.ndarray
    matched_element_ids: np.ndarray
    color_counts: Counter
    element_counts: Counter


# D65 reference white for sRGB
_D65 = np.array([95.047, 100.0, 108.883], dtype=np.float64)


def load_image_rgb(image_path: str | Path) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def save_image_rgb(image_array: np.ndarray, output_path: str | Path) -> None:
    clipped = np.clip(image_array, 0, 255).astype(np.uint8)
    Image.fromarray(clipped, mode="RGB").save(output_path)


def srgb_to_linear(rgb_01: np.ndarray) -> np.ndarray:
    rgb_01 = np.clip(rgb_01, 0.0, 1.0)
    threshold = 0.04045
    return np.where(
        rgb_01 <= threshold,
        rgb_01 / 12.92,
        ((rgb_01 + 0.055) / 1.055) ** 2.4,
    )


def rgb_to_xyz(rgb_255: np.ndarray) -> np.ndarray:
    rgb_01 = np.asarray(rgb_255, dtype=np.float64) / 255.0
    linear = srgb_to_linear(rgb_01)

    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )

    xyz = linear @ matrix.T
    return xyz * 100.0


def xyz_to_lab(xyz: np.ndarray) -> np.ndarray:
    xyz_scaled = np.asarray(xyz, dtype=np.float64) / _D65

    epsilon = 216 / 24389
    kappa = 24389 / 27

    f_xyz = np.where(
        xyz_scaled > epsilon,
        np.cbrt(xyz_scaled),
        (kappa * xyz_scaled + 16.0) / 116.0,
    )

    l = 116.0 * f_xyz[..., 1] - 16.0
    a = 500.0 * (f_xyz[..., 0] - f_xyz[..., 1])
    b = 200.0 * (f_xyz[..., 1] - f_xyz[..., 2])

    return np.stack([l, a, b], axis=-1)


def rgb_to_lab(rgb_255: np.ndarray) -> np.ndarray:
    return xyz_to_lab(rgb_to_xyz(rgb_255))


def delta_e_ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """
    Compute CIEDE2000 color difference.
    lab1: shape (N, 3)
    lab2: shape (M, 3)
    returns: shape (N, M)
    """
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)

    L1 = lab1[:, None, 0]
    a1 = lab1[:, None, 1]
    b1 = lab1[:, None, 2]

    L2 = lab2[None, :, 0]
    a2 = lab2[None, :, 1]
    b2 = lab2[None, :, 2]

    C1 = np.sqrt(a1**2 + b1**2)
    C2 = np.sqrt(a2**2 + b2**2)
    C_bar = (C1 + C2) / 2.0

    C_bar7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0**7 + 1e-12)))

    a1_prime = (1.0 + G) * a1
    a2_prime = (1.0 + G) * a2

    C1_prime = np.sqrt(a1_prime**2 + b1**2)
    C2_prime = np.sqrt(a2_prime**2 + b2**2)

    h1_prime = np.degrees(np.arctan2(b1, a1_prime)) % 360.0
    h2_prime = np.degrees(np.arctan2(b2, a2_prime)) % 360.0

    delta_L_prime = L2 - L1
    delta_C_prime = C2_prime - C1_prime

    h_diff = h2_prime - h1_prime
    h_sum = h1_prime + h2_prime

    delta_h_prime = np.where(
        (C1_prime * C2_prime) == 0,
        0.0,
        np.where(
            np.abs(h_diff) <= 180.0,
            h_diff,
            np.where(h_diff > 180.0, h_diff - 360.0, h_diff + 360.0),
        ),
    )

    delta_H_prime = 2.0 * np.sqrt(C1_prime * C2_prime) * np.sin(np.radians(delta_h_prime / 2.0))

    L_bar_prime = (L1 + L2) / 2.0
    C_bar_prime = (C1_prime + C2_prime) / 2.0

    h_bar_prime = np.where(
        (C1_prime * C2_prime) == 0,
        h_sum,
        np.where(
            np.abs(h_diff) <= 180.0,
            h_sum / 2.0,
            np.where(h_sum < 360.0, (h_sum + 360.0) / 2.0, (h_sum - 360.0) / 2.0),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_prime - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_prime))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_prime + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_prime - 63.0))
    )

    delta_theta = 30.0 * np.exp(-(((h_bar_prime - 275.0) / 25.0) ** 2))
    C_bar_prime7 = C_bar_prime**7
    R_C = 2.0 * np.sqrt(C_bar_prime7 / (C_bar_prime7 + 25.0**7 + 1e-12))

    S_L = 1.0 + (0.015 * ((L_bar_prime - 50.0) ** 2)) / np.sqrt(20.0 + ((L_bar_prime - 50.0) ** 2))
    S_C = 1.0 + 0.045 * C_bar_prime
    S_H = 1.0 + 0.015 * C_bar_prime * T

    R_T = -np.sin(np.radians(2.0 * delta_theta)) * R_C

    delta_E = np.sqrt(
        (delta_L_prime / S_L) ** 2
        + (delta_C_prime / S_C) ** 2
        + (delta_H_prime / S_H) ** 2
        + R_T * (delta_C_prime / S_C) * (delta_H_prime / S_H)
    )

    return delta_E


def quantize_image_to_palette_lab(
    image_rgb: np.ndarray,
    palette: LegoPalette,
) -> QuantizationResult:
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected image_rgb to have shape (height, width, 3).")
    if not palette.colors:
        raise ValueError("Palette contains no colors.")

    height, width, _ = image_rgb.shape
    flat_pixels = image_rgb.reshape(-1, 3).astype(np.float64)

    palette_rgb = np.array([color.rgb for color in palette.colors], dtype=np.float64)

    pixel_lab = rgb_to_lab(flat_pixels)
    palette_lab = rgb_to_lab(palette_rgb)

    distances = delta_e_ciede2000(pixel_lab, palette_lab)
    best_indices = np.argmin(distances, axis=1)

    recolored_flat = palette_rgb[best_indices].astype(np.uint8)
    recolored_image = recolored_flat.reshape(height, width, 3)
    palette_index_map = best_indices.reshape(height, width)

    color_names = np.array([color.color_name for color in palette.colors], dtype=object)
    default_element_ids = np.array(
        [color.default_element_id or f"UNASSIGNED::{color.color_name}" for color in palette.colors],
        dtype=object,
    )

    matched_color_names = color_names[best_indices].reshape(height, width)
    matched_element_ids = default_element_ids[best_indices].reshape(height, width)

    color_counts = Counter(matched_color_names.ravel())
    element_counts = Counter(matched_element_ids.ravel())

    return QuantizationResult(
        recolored_image=recolored_image,
        palette_index_map=palette_index_map,
        matched_color_names=matched_color_names,
        matched_element_ids=matched_element_ids,
        color_counts=color_counts,
        element_counts=element_counts,
    )


def save_piece_breakdown_csv(
    csv_path: str | Path,
    quantization_result: QuantizationResult,
    total_pieces: int,
    palette: LegoPalette,
) -> pd.DataFrame:
    """
    Save piece breakdown with optional price_each and estimated_cost.
    """
    rows: list[dict] = []

    for element_id, count in sorted(
        quantization_result.element_counts.items(),
        key=lambda item: (-item[1], item[0]),
    ):
        if str(element_id).startswith("UNASSIGNED::"):
            color_name = str(element_id).split("UNASSIGNED::", 1)[1]
            part_name = ""
            price_each = None
        else:
            element = palette.elements_by_id.get(str(element_id))
            if element is None:
                color_name = ""
                part_name = ""
                price_each = None
            else:
                color_name = element.color_name
                part_name = element.part_name
                price_each = element.price_each

        estimated_cost = None
        if price_each is not None:
            estimated_cost = round(float(price_each) * int(count), 4)

        rows.append(
            {
                "color_name": color_name,
                "element_id": element_id,
                "part_name": part_name,
                "count": int(count),
                "percent_of_total": round(int(count) / total_pieces * 100.0, 4),
                "price_each": price_each,
                "estimated_cost": estimated_cost,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    return df