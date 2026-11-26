import pytest
from app.errors import ClassificationInputError
from infra.region_crop import prepare_region_mask

from packages.domain.bounding_box import BoundingBox


@pytest.mark.parametrize("coords", [
    (1, 1, 1.1, 1.1),
    (20, 0, 25, 5),
    (100, 100, 110, 110),
    (-10, -10, -1, -1),
])
def test_empty_or_outside_crop_is_rejected(coords: tuple[float, ...]) -> None:
    box = BoundingBox.from_xyxy(*coords)
    with pytest.raises(ClassificationInputError):
        prepare_region_mask((20, 20), box)


def test_polygon_with_overlapping_aabb_but_no_image_pixels_is_rejected() -> None:
    box = BoundingBox([(5, 20), (20, 5), (25, 10), (10, 25)])
    with pytest.raises(ClassificationInputError, match="no pixels"):
        prepare_region_mask((10, 10), box)


def test_partial_overlap_keeps_original_crop_bounds_and_padding() -> None:
    box = BoundingBox.from_xyxy(-2, -2, 5, 5)
    mask, coords = prepare_region_mask((20, 20), box)
    assert coords == (-2, -2, 5, 5)
    assert mask.crop(coords).size == (7, 7)
    assert mask.crop(coords).getpixel((0, 0)) == 0
    assert mask.crop(coords).getpixel((3, 3)) == 255


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_geometry_is_rejected_before_rasterization(value: float) -> None:
    box = BoundingBox.from_xyxy(0, 0, 10, 10)
    box.corners = ((value, 0), (10, 0), (10, 10), (0, 10))
    with pytest.raises(ClassificationInputError, match="finite"):
        prepare_region_mask((20, 20), box)


@pytest.mark.parametrize("coords", [
    (-20000, -20000, 20, 20),
    (-20000, 0, 20, 1),
    (0, -20000, 1, 20),
    (-5000, -5000, 20, 20),
])
def test_oversized_crop_is_rejected_before_image_allocation(coords, monkeypatch) -> None:
    from unittest.mock import Mock

    import infra.region_crop as crop

    box = BoundingBox.from_xyxy(*coords)
    allocate = Mock(side_effect=AssertionError("Must reject before allocating a mask."))
    monkeypatch.setattr(crop.Image, "new", allocate)

    with pytest.raises(ClassificationInputError, match="resource limit"):
        prepare_region_mask((20, 20), box)

    allocate.assert_not_called()


@pytest.mark.parametrize("right, bottom, accepted", [
    (20, 5, True),      # Both the side and area limits are inclusive.
    (21, 1, False),     # Width limit, even with a small area.
    (1, 21, False),     # Height limit, even with a small area.
    (11, 10, False),    # Area limit with both sides below their limit.
    (10.49, 10, True),  # Match Pillow's rounding before testing area.
    (10.51, 10, False),
])
def test_resource_limits_use_rounded_dimensions(right, bottom, accepted, monkeypatch) -> None:
    import infra.region_crop as crop

    monkeypatch.setattr(crop, "MAX_CROP_SIDE", 20)
    monkeypatch.setattr(crop, "MAX_CROP_PIXELS", 100)
    box = BoundingBox.from_xyxy(0, 0, right, bottom)
    if accepted:
        mask, coords = prepare_region_mask((20, 20), box)
        assert mask.crop(coords).size == (round(right), round(bottom))
    else:
        with pytest.raises(ClassificationInputError, match="resource limit"):
            prepare_region_mask((20, 20), box)


@pytest.mark.parametrize("count, accepted", [(0, True), (1, True), (2, True), (3, False), (50, False)])
def test_batch_budget_counts_duplicate_padded_crops_without_allocation(count, accepted, monkeypatch):
    from unittest.mock import Mock

    import infra.region_crop as crop

    # The original regression: tiny input image, but each padded crop is 4096x4096.
    box = BoundingBox.from_xyxy(-4076, -4076, 20, 20)
    allocate = Mock(side_effect=AssertionError("Budget checks must not allocate images."))
    monkeypatch.setattr(crop.Image, "new", allocate)
    if accepted:
        crop.validate_batch_crop_size([box] * count)
    else:
        with pytest.raises(ClassificationInputError, match="Batch crop area"):
            crop.validate_batch_crop_size([box] * count)
    allocate.assert_not_called()


@pytest.mark.parametrize("coords, count, accepted", [
    ((0, 0, 2, 2), 50, True),
    ((0, 0, 2, 2), 51, False),
    ((0, 0, 10.49, 10), 2, True),
    ((0, 0, 10.51, 10), 2, False),
])
def test_batch_budget_sums_small_crops_and_uses_pillow_rounding(coords, count, accepted, monkeypatch):
    import infra.region_crop as crop

    monkeypatch.setattr(crop, "MAX_BATCH_CROP_PIXELS", 200)
    boxes = [BoundingBox.from_xyxy(*coords)] * count
    if accepted:
        crop.validate_batch_crop_size(boxes)
    else:
        with pytest.raises(ClassificationInputError, match="Batch crop area"):
            crop.validate_batch_crop_size(boxes)


def test_batch_budget_rejects_one_pixel_over_the_limit(monkeypatch):
    import infra.region_crop as crop

    monkeypatch.setattr(crop, "MAX_BATCH_CROP_PIXELS", 200)
    boxes = [BoundingBox.from_xyxy(0, 0, 10, 10)] * 2
    crop.validate_batch_crop_size(boxes)
    boxes.append(BoundingBox.from_xyxy(0, 0, 1, 1))
    with pytest.raises(ClassificationInputError, match="Batch crop area"):
        crop.validate_batch_crop_size(boxes)
