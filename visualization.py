import matplotlib.pyplot as plt
import numpy as np


def show_image(image_array: np.ndarray, title: str = "Downsampled LEGO Mosaic Preview") -> None:
    """
    Display the downsampled image in a window.
    """
    display_image = np.clip(image_array, 0, 255).astype(np.uint8)

    plt.figure(figsize=(8, 8))
    plt.imshow(display_image)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()