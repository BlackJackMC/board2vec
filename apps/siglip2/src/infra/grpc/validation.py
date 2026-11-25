import io
import warnings

from app.errors import ClassificationInputError
from domain.classification import ClassifyRegionsRequest
from infra.region_crop import prepare_region_mask
from PIL import Image, UnidentifiedImageError


def validate_image(request: ClassifyRegionsRequest) -> tuple[int, int]:
    if request.board is None:
        raise ClassificationInputError("Board is needed to classify regions.")
    if not request.board.data:
        raise ClassificationInputError("Board image data must not be empty.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(request.board.data)) as image:
                image.load()
                image.convert("RGB")
                return image.size
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
    ) as error:
        raise ClassificationInputError("Board data cannot be decoded as a supported image.") from error


def validate_regions(request: ClassifyRegionsRequest, image_size: tuple[int, int]) -> None:
    for index, region in enumerate(request.regions):
        if region.bounding_box is None:
            raise ClassificationInputError(f"Region at index {index} is missing its bounding box.")
        try:
            prepare_region_mask(image_size, region.bounding_box)
        except ClassificationInputError as error:
            raise ClassificationInputError(f"Region at index {index}: {error}") from error
