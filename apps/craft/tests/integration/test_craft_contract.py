import re
from pathlib import Path

import pytest

CONTRACT_DIR = Path(__file__).resolve().parents[4] / "packages" / "contracts"

CRAFT_CONTRACT_PATH = CONTRACT_DIR / "craft.proto"
COMMON_CONTRACT_PATH = CONTRACT_DIR / "common.proto"


@pytest.fixture(scope="module")
def craft_proto() -> str:
    if not CRAFT_CONTRACT_PATH.exists():
        pytest.fail(f"Contract file not found: {CRAFT_CONTRACT_PATH}")

    return CRAFT_CONTRACT_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def common_proto() -> str:
    if not COMMON_CONTRACT_PATH.exists():
        pytest.fail(f"Contract file not found: {COMMON_CONTRACT_PATH}")

    return COMMON_CONTRACT_PATH.read_text(encoding="utf-8")


def _extract_block(
    block_type: str,
    block_name: str,
    content: str,
) -> str:
    pattern = (
        rf"{block_type}\s+"
        rf"{block_name}\s*"
        r"\{([^}]+)\}"
    )
    match = re.search(pattern, content)

    assert match is not None, f"{block_type.capitalize()} '{block_name}' is missing."
    return match.group(1)


def _assert_field_exists(
    body: str,
    field_rule_and_type: str,
    field_name: str,
    tag: int,
) -> None:
    pattern = (
        rf"{field_rule_and_type}\s+"
        rf"{field_name}\s*=\s*{tag}\s*;"
    )

    assert re.search(pattern, body) is not None, (
        f"Expected field '{field_rule_and_type} {field_name} = {tag};' not found."
    )


def test_proto_header_is_valid(craft_proto: str) -> None:
    assert 'syntax = "proto3";' in craft_proto
    assert "package board2vec.craft.v1;" in craft_proto
    assert 'import "common.proto";' in craft_proto
    assert "python_package" not in craft_proto


def test_service_exposes_detect_rpc(craft_proto: str) -> None:
    service_body = _extract_block(
        "service",
        "CraftDetectionService",
        craft_proto,
    )

    rpc_pattern = (
        r"rpc\s+Detect\s*"
        r"\(\s*DetectRequest\s*\)\s*"
        r"returns\s*"
        r"\(\s*DetectResponse\s*\)\s*;"
    )

    assert re.search(rpc_pattern, service_body) is not None


@pytest.mark.parametrize(
    "forbidden_term",
    ["image_url", "base64", "bytes"],
)
def test_detect_request_rejects_unsafe_or_encoded_payloads(
    craft_proto: str,
    forbidden_term: str,
) -> None:
    request_body = _extract_block(
        "message",
        "DetectRequest",
        craft_proto,
    )

    assert forbidden_term not in request_body.lower()


def test_detect_request_requires_image_id(craft_proto: str) -> None:
    request_body = _extract_block(
        "message",
        "DetectRequest",
        craft_proto,
    )

    _assert_field_exists(
        request_body,
        "string",
        "image_id",
        tag=1,
    )


def test_detect_response_schema(craft_proto: str) -> None:
    response_body = _extract_block(
        "message",
        "DetectResponse",
        craft_proto,
    )

    _assert_field_exists(
        response_body,
        r"repeated\s+common\.v1\.BoundingBox",
        "boxes",
        tag=1,
    )


def test_bounding_box_schema(common_proto: str) -> None:
    box_body = _extract_block(
        "message",
        "BoundingBox",
        common_proto,
    )

    _assert_field_exists(
        box_body,
        r"repeated\s+Point",
        "corners",
        tag=1,
    )


def test_point_schema(common_proto: str) -> None:
    point_body = _extract_block(
        "message",
        "Point",
        common_proto,
    )

    _assert_field_exists(point_body, "double", "x", tag=1)
    _assert_field_exists(point_body, "double", "y", tag=2)
