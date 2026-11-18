import re
from pathlib import Path
import pytest

CONTRACT_PATH = Path(__file__).resolve().parents[1] / "craft.proto"

@pytest.fixture(scope="module")
def proto_content() -> str:
    if not CONTRACT_PATH.exists():
        pytest.fail(f"Contract file not found at: {CONTRACT_PATH}")
    return CONTRACT_PATH.read_text(encoding="utf-8")

def _extract_block(block_type: str, block_name: str, content: str) -> str:
    pattern = (
        rf"{block_type}\s+"
        rf"{block_name}\s*"
        r"\{([^}]+)\}"
    )
    match = re.search(pattern, content)
    assert match is not None, f"{block_type.capitalize()} '{block_name}' is missing."
    return match.group(1)

def _assert_field_exists(body: str, field_rule_and_type: str, field_name: str, tag: int) -> None:
    pattern = (
        rf"{field_rule_and_type}\s+"
        rf"{field_name}\s*=\s*{tag}\s*;"
    )
    error_msg = f"Expected field '{field_rule_and_type} {field_name} = {tag};' not found."

    assert re.search(pattern, body) is not None, error_msg

def test_proto_header_is_valid(proto_content: str) -> None:
    assert 'syntax = "proto3";' in proto_content
    assert "package board2vec.craft.v1;" in proto_content
    assert "python_package" not in proto_content


def test_service_exposes_detect_rpc(proto_content: str) -> None:
    service_body = _extract_block("service", "CraftDetectionService", proto_content)
    rpc_pattern = (
        r"rpc\s+Detect\s*"
        r"\(\s*DetectRequest\s*\)\s*"
        r"returns\s*"
        r"\(\s*DetectResponse\s*\)\s*;"
    )
    assert re.search(rpc_pattern, service_body) is not None


@pytest.mark.parametrize("forbidden_term", ["image_url", "base64", "bytes"])
def test_detect_request_rejects_unsafe_or_encoded_payloads(proto_content: str, forbidden_term: str) -> None:
    request_body = _extract_block("message", "DetectRequest", proto_content)
    assert forbidden_term not in request_body.lower()

def test_detect_request_requires_image_id(proto_content: str) -> None:
    request_body = _extract_block("message", "DetectRequest", proto_content)
    _assert_field_exists(request_body, "string", "image_id", tag=1)

def test_detect_response_schema(proto_content: str) -> None:
    response_body = _extract_block("message", "DetectResponse", proto_content)
    _assert_field_exists(response_body, r"repeated\s+BoundingBox", "boxes", tag=1)

def test_bounding_box_schema(proto_content: str) -> None:
    box_body = _extract_block("message", "BoundingBox", proto_content)
    _assert_field_exists(box_body, r"repeated\s+Point", "corners", tag=1)

def test_point_schema(proto_content: str) -> None:
    point_body = _extract_block("message", "Point", proto_content)
    _assert_field_exists(point_body, "double", "x", tag=1)
    _assert_field_exists(point_body, "double", "y", tag=2)