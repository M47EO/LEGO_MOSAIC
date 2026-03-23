import numpy as np


def overlap_1d(a0: float, a1: float, b0: float, b1: float) -> float:
    """
    Compute the overlap length between intervals [a0, a1] and [b0, b1].
    """
    return max(0.0, min(a1, b1) - max(a0, b0))


def resize_area_exact(image: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    """
    Resize an RGB image using exact area-weighted downsampling.

    Parameters
    ----------
    image : np.ndarray
        Input image array of shape (src_height, src_width, 3)
    target_width : int
        Output width in pixels/pieces
    target_height : int
        Output height in pixels/pieces

    Returns
    -------
    np.ndarray
        Resized image array of shape (target_height, target_width, 3)
    """
    src_height, src_width, channels = image.shape

    if channels != 3:
        raise ValueError("Expected an RGB image with 3 channels.")

    if target_width <= 0 or target_height <= 0:
        raise ValueError("Target dimensions must be positive.")

    output = np.zeros((target_height, target_width, 3), dtype=np.float64)

    x_scale = src_width / target_width
    y_scale = src_height / target_height

    for out_y in range(target_height):
        y0 = out_y * y_scale
        y1 = (out_y + 1) * y_scale

        src_y_start = int(np.floor(y0))
        src_y_end = int(np.ceil(y1))

        for out_x in range(target_width):
            x0 = out_x * x_scale
            x1 = (out_x + 1) * x_scale

            src_x_start = int(np.floor(x0))
            src_x_end = int(np.ceil(x1))

            weighted_sum = np.zeros(3, dtype=np.float64)
            total_area = 0.0

            for src_y in range(src_y_start, src_y_end):
                if src_y < 0 or src_y >= src_height:
                    continue

                y_overlap = overlap_1d(y0, y1, src_y, src_y + 1)
                if y_overlap == 0:
                    continue

                for src_x in range(src_x_start, src_x_end):
                    if src_x < 0 or src_x >= src_width:
                        continue

                    x_overlap = overlap_1d(x0, x1, src_x, src_x + 1)
                    if x_overlap == 0:
                        continue

                    area = x_overlap * y_overlap
                    weighted_sum += image[src_y, src_x] * area
                    total_area += area

            if total_area > 0:
                output[out_y, out_x] = weighted_sum / total_area
            else:
                output[out_y, out_x] = 0.0

    return output