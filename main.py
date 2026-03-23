from __future__ import annotations

from pathlib import Path

from image_utils import (
    list_images_in_folder,
    print_image_menu,
    choose_image,
    load_image,
    save_image,
)
from lego_lab import (
    quantize_image_to_palette_lab,
    save_image_rgb,
    save_piece_breakdown_csv,
)
from lego_palette import build_lego_palette
from mosaic_metrics import compute_piece_count, compute_physical_dimensions
from resize_area_exact import resize_area_exact
from structure_metrics import (
    compute_structural_target_size,
    compute_structure_summary,
    save_structure_summary_csv,
)
from visualization import show_image


# ----------------------------
# User-editable paths
# ----------------------------

BASE_DIR = "/Users/mateo/Desktop/legos/LEGO_MOSAIC"
IMAGES_FOLDER = f"/Users/mateo/Desktop/legos/images"
OUTPUT_FOLDER = f"/Users/mateo/Desktop/legos/OUTPUT"

VISUAL_PALETTE_CSV = f"{BASE_DIR}/lego_visual_palette.csv"
ELEMENT_MAPPING_CSV = f"{BASE_DIR}/lego_element_mapping.csv"

# ----------------------------
# Mosaic sizing
# Exactly one of these must be set.
# The user-provided dimension must be a multiple of 16.
# ----------------------------

TARGET_WIDTH = 64
TARGET_HEIGHT = None

# ----------------------------
# Physical / structure settings
# ----------------------------

STUD_MM = 8.0
BASEPLATE_SIZE = 16
PEGS_PER_SHARED_FACE = 3
INCLUDE_TRANSPARENT = False

# ----------------------------
# Structure pricing
# ----------------------------

BASEPLATE_PRICE_EACH = 3.30
PEG_PRICE_EACH = 0.06


def print_results(results: dict) -> None:
    """
    Print high-level mosaic summary.
    """
    print("\n--- LEGO Mosaic Results ---")
    print(f"Original image size: {results['original_width']} x {results['original_height']} pixels")
    print(f"Target mosaic size:  {results['target_width']} x {results['target_height']} pieces")
    print(f"Total pieces:        {results['piece_count']}")
    print(
        f"Physical width:      "
        f"{results['width_mm']:.1f} mm / {results['width_cm']:.1f} cm | "
        f"{results['width_in']:.2f} in / {results['width_ft']:.2f} ft"
    )
    print(
        f"Physical height:     "
        f"{results['height_mm']:.1f} mm / {results['height_cm']:.1f} cm | "
        f"{results['height_in']:.2f} in / {results['height_ft']:.2f} ft"
    )
    print(f"Saved averaged preview: {results['averaged_preview_path']}")
    print(f"Saved LEGO LAB preview: {results['lego_preview_path']}")
    print(f"Saved piece breakdown CSV: {results['piece_breakdown_csv_path']}")
    print(f"Saved structure summary CSV: {results['structure_summary_csv_path']}")
    print(f"Estimated total cost: ${results['estimated_total_cost']:.2f}")


def run_pipeline() -> None:
    """
    Full pipeline:
    1. choose image
    2. compute structurally valid final size
    3. resize/downsample to final build grid
    4. load LEGO palette from CSVs
    5. quantize image to nearest LEGO colors in LAB
    6. save preview images
    7. save piece breakdown + structure summary CSVs
    8. print final summary
    """
    images = list_images_in_folder(IMAGES_FOLDER)
    if not images:
        print(f"No images found in: {IMAGES_FOLDER}")
        return

    print_image_menu(images)
    selected_image = choose_image(images)

    image = load_image(str(selected_image))
    original_height, original_width, _ = image.shape

    final_width, final_height = compute_structural_target_size(
        original_width=original_width,
        original_height=original_height,
        target_width=TARGET_WIDTH,
        target_height=TARGET_HEIGHT,
        multiple=BASEPLATE_SIZE,
    )

    resized = resize_area_exact(
        image=image,
        target_width=final_width,
        target_height=final_height,
    )

    output_dir = Path(OUTPUT_FOLDER)
    output_dir.mkdir(parents=True, exist_ok=True)

    averaged_preview_path = output_dir / f"{selected_image.stem}_averaged_{final_width}x{final_height}.png"
    save_image(resized, str(averaged_preview_path))

    palette = build_lego_palette(
        visual_palette_csv=VISUAL_PALETTE_CSV,
        element_mapping_csv=ELEMENT_MAPPING_CSV,
        include_transparent=INCLUDE_TRANSPARENT,
    )

    quantization = quantize_image_to_palette_lab(
        image_rgb=resized.round().clip(0, 255).astype("uint8"),
        palette=palette,
    )

    lego_preview_path = output_dir / f"{selected_image.stem}_lego_lab_{final_width}x{final_height}.png"
    save_image_rgb(quantization.recolored_image, lego_preview_path)

    piece_breakdown_csv_path = output_dir / f"{selected_image.stem}_piece_breakdown_{final_width}x{final_height}.csv"
    piece_breakdown_df = save_piece_breakdown_csv(
        csv_path=piece_breakdown_csv_path,
        quantization_result=quantization,
        total_pieces=final_width * final_height,
        palette=palette,
    )

    tile_cost = float(piece_breakdown_df["estimated_cost"].fillna(0.0).sum())

    structure_summary = compute_structure_summary(
        final_width=final_width,
        final_height=final_height,
        baseplate_size=BASEPLATE_SIZE,
        pegs_per_shared_face=PEGS_PER_SHARED_FACE,
        baseplate_price_each=BASEPLATE_PRICE_EACH,
        peg_price_each=PEG_PRICE_EACH,
    )

    structure_summary_csv_path = output_dir / f"{selected_image.stem}_structure_summary_{final_width}x{final_height}.csv"
    save_structure_summary_csv(
        csv_path=structure_summary_csv_path,
        structure_summary=structure_summary,
    )

    piece_count = compute_piece_count(final_width, final_height)
    physical = compute_physical_dimensions(final_width, final_height, stud_mm=STUD_MM)

    estimated_total_cost = (
        tile_cost
        + structure_summary["estimated_baseplate_cost"]
        + structure_summary["estimated_peg_cost"]
    )

    results = {
        "original_width": original_width,
        "original_height": original_height,
        "target_width": final_width,
        "target_height": final_height,
        "piece_count": piece_count,
        "averaged_preview_path": str(averaged_preview_path),
        "lego_preview_path": str(lego_preview_path),
        "piece_breakdown_csv_path": str(piece_breakdown_csv_path),
        "structure_summary_csv_path": str(structure_summary_csv_path),
        "estimated_total_cost": estimated_total_cost,
        **physical,
    }

    print_results(results)

    show_image(resized, title=f"Averaged mosaic preview: {selected_image.name}")
    show_image(quantization.recolored_image, title=f"LEGO LAB preview: {selected_image.name}")


if __name__ == "__main__":
    run_pipeline()