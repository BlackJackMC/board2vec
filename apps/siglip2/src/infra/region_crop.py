import math

from app.errors import ClassificationInputError
from PIL import Image, ImageDraw

from packages.domain.bounding_box import BoundingBox

# Per-crop resource limits, shared by RPC validation and direct model calls.
MAX_CROP_PIXELS = 16_777_216
MAX_CROP_SIDE = 16_384

def prepare_region_mask(
    image_size: tuple[int, int], box: BoundingBox
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    if not all(math.isfinite(value) for point in box.corners for value in point):
        raise ClassificationInputError("Region coordinates must be finite.")

    xs, ys = zip(*box.corners, strict=True)
    coords = (min(xs), min(ys), max(xs), max(ys))
    left, top, right, bottom = (round(value) for value in coords)
    if right <= left or bottom <= top:
        raise ClassificationInputError("Region crop is empty after rasterization.")
    crop_width, crop_height = right - left, bottom - top
    if (
        crop_width > MAX_CROP_SIDE
        or crop_height > MAX_CROP_SIDE
        or crop_width * crop_height > MAX_CROP_PIXELS
    ):
        raise ClassificationInputError(
            f"Region crop exceeds the resource limit: each side must be at most "
            f"{MAX_CROP_SIDE} pixels and area at most {MAX_CROP_PIXELS} pixels."
        )

    width, height = image_size
    intersection = (max(0, left), max(0, top), min(width, right), min(height, bottom))
    if intersection[2] <= intersection[0] or intersection[3] <= intersection[1]:
        raise ClassificationInputError("Region does not overlap the referenced image.")

    mask = Image.new("L", image_size, 0)
    ImageDraw.Draw(mask).polygon(box.corners, fill=255)
    if mask.crop(intersection).getbbox() is None:
        raise ClassificationInputError("Region mask contains no pixels inside the referenced image.")

    return mask, coords
