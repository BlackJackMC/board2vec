import math

from app.errors import ClassificationInputError
from PIL import Image, ImageDraw

from packages.domain.bounding_box import BoundingBox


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

    width, height = image_size
    intersection = (max(0, left), max(0, top), min(width, right), min(height, bottom))
    if intersection[2] <= intersection[0] or intersection[3] <= intersection[1]:
        raise ClassificationInputError("Region does not overlap the referenced image.")

    mask = Image.new("L", image_size, 0)
    ImageDraw.Draw(mask).polygon(box.corners, fill=255)
    if mask.crop(intersection).getbbox() is None:
        raise ClassificationInputError("Region mask contains no pixels inside the referenced image.")

    return mask, coords
