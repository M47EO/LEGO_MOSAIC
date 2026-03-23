from pathlib import Path
from PIL import Image
import numpy as np


VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def list_images_in_folder(folder_path: str) -> list[Path]:
    """
    Return a sorted list of valid image files in the folder.
    """
    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(f"Image folder does not exist: {folder_path}")

    if not folder.is_dir():
        raise NotADirectoryError(f"Provided path is not a folder: {folder_path}")

    images = [
        file_path
        for file_path in folder.iterdir()
        if file_path.is_file() and file_path.suffix.lower() in VALID_EXTENSIONS
    ]

    images.sort(key=lambda p: p.name.lower())
    return images


def print_image_menu(images: list[Path]) -> None:
    """
    Print a numbered list of available images.
    """
    print("\nAvailable images:\n")
    for index, image_path in enumerate(images, start=1):
        print(f"{index}. {image_path.name}")
    print()


def choose_image(images: list[Path]) -> Path:
    """
    Prompt the user to select an image by number.
    """
    while True:
        try:
            choice = int(input("Enter the image number you want to use: "))
            if 1 <= choice <= len(images):
                return images[choice - 1]
            print(f"Please enter a number between 1 and {len(images)}.")
        except ValueError:
            print("Please enter a valid integer.")


def load_image(image_path: str) -> np.ndarray:
    """
    Load an image from disk as an RGB NumPy array.
    Output shape: (height, width, 3)
    """
    image = Image.open(image_path).convert("RGB")
    return np.array(image, dtype=np.float64)


def save_image(image_array: np.ndarray, output_path: str) -> None:
    """
    Save an RGB NumPy array to disk as an image.
    """
    clipped = np.clip(image_array, 0, 255).astype(np.uint8)
    image = Image.fromarray(clipped, mode="RGB")
    image.save(output_path)


def compute_target_size(
    original_width: int,
    original_height: int,
    target_width: int | None = None,
    target_height: int | None = None,
) -> tuple[int, int]:
    """
    Compute target dimensions while preserving aspect ratio if only one
    target dimension is provided.
    """
    if target_width is not None and target_height is not None:
        if target_width <= 0 or target_height <= 0:
            raise ValueError("Target dimensions must be positive.")
        return target_width, target_height

    if target_width is not None:
        if target_width <= 0:
            raise ValueError("Target width must be positive.")
        target_height = round(original_height * target_width / original_width)
        return target_width, max(1, target_height)

    if target_height is not None:
        if target_height <= 0:
            raise ValueError("Target height must be positive.")
        target_width = round(original_width * target_height / original_height)
        return max(1, target_width), target_height

    raise ValueError("You must provide target_width, target_height, or both.")