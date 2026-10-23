
import cv2
import numpy as np


def validate_corners(corners, image_shape):
    """Validate corners ordered as TL, TR, BR, BL."""
    try:
        points = np.asarray(corners, dtype=np.float32)
    except (TypeError, ValueError):
        return False

    if points.shape != (4, 2):
        return False

    if not np.isfinite(points).all():
        return False

    height, width = image_shape[:2]

    if np.any(points[:, 0] < 0) or np.any(points[:, 0] >= width):
        return False

    if np.any(points[:, 1] < 0) or np.any(points[:, 1] >= height):
        return False

    if not cv2.isContourConvex(points):
        return False

    if cv2.contourArea(points) < 100:
        return False

    return True


def rectify_board(image, corners):
    """Rectify the board and return image, homography, and size."""
    if image is None or image.size == 0:
        raise ValueError("Invalid input image")

    if not validate_corners(corners, image.shape):
        raise ValueError("Invalid board corners")

    tl, tr, br, bl = np.asarray(corners, dtype=np.float32)

    top_width = np.linalg.norm(tr - tl)
    bottom_width = np.linalg.norm(br - bl)
    left_height = np.linalg.norm(bl - tl)
    right_height = np.linalg.norm(br - tr)

    output_width = int(round(max(top_width, bottom_width)))
    output_height = int(round(max(left_height, right_height)))

    if output_width < 2 or output_height < 2:
        raise ValueError("Invalid output dimensions")

    destination = np.float32([
        [0, 0],
        [output_width - 1, 0],
        [output_width - 1, output_height - 1],
        [0, output_height - 1]
    ])

    matrix = cv2.getPerspectiveTransform(
        np.float32([tl, tr, br, bl]),
        destination
    )

    rectified = cv2.warpPerspective(
        image,
        matrix,
        (output_width, output_height)
    )

    return rectified, matrix, (output_width, output_height)
