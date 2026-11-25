import re
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = REPOSITORY_ROOT / "packages" / "contracts" / "inksight.proto"

EXPECTED_MESSAGES = {
    "HandwritingRegion",
    "VectorizeRequest",
    "VectorizationResult",
    "VectorizeResponse",
}


def load_contract() -> str:
    return CONTRACT_PATH.read_text(encoding="utf-8")


def extract_block(source: str, kind: str, name: str) -> str:
    match = re.search(rf"\b{kind}\s+{re.escape(name)}\s*\{{", source)
    assert match is not None, f"Missing {kind} {name}"

    depth = 1
    index = match.end()

    while index < len(source) and depth:
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1

        index += 1

    assert depth == 0, f"Unclosed {kind} {name}"
    return source[match.end() : index - 1]


def compact(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def test_contract_declares_proto3_and_versioned_package():
    contract = load_contract()

    assert 'syntax = "proto3";' in contract
    assert "package inksight.v1;" in contract


def test_contract_declares_unary_vectorize_rpc():
    service = compact(
        extract_block(load_contract(), "service", "InkSightService")
    )

    assert (
        "rpc Vectorize(VectorizeRequest) "
        "returns (VectorizeResponse);"
    ) in service
    assert "stream" not in service


def test_contract_declares_expected_messages():
    messages = set(
        re.findall(
            r"^message\s+(\w+)\s*\{",
            load_contract(),
            re.MULTILINE,
        )
    )

    assert messages == EXPECTED_MESSAGES


def test_shared_bounding_box_schema():
    assert 'import "common.proto";' in load_contract()

    common_path = CONTRACT_PATH.with_name("common.proto")
    common = common_path.read_text(encoding="utf-8")
    assert "package common.v1;" in common

    point = compact(extract_block(common, "message", "Point"))
    assert "double x = 1;" in point
    assert "double y = 2;" in point

    box = compact(extract_block(common, "message", "BoundingBox"))
    assert "repeated Point corners = 1;" in box

def test_handwriting_region_schema_is_strict():
    region = compact(
        extract_block(load_contract(), "message", "HandwritingRegion")
    )

    assert "string region_id = 1;" in region
    assert "common.v1.BoundingBox bounding_box = 2;" in region


def test_request_uses_image_id_without_embedding_image_data():
    request = compact(
        extract_block(load_contract(), "message", "VectorizeRequest")
    )

    assert "string image_id = 1;" in request
    assert "repeated HandwritingRegion regions = 2;" in request

    forbidden_fields = {
        "image",
        "image_data",
        "image_bytes",
        "base64",
        "image_url",
    }

    for field_name in forbidden_fields:
        assert not re.search(
            rf"\b(?:string|bytes)\s+{field_name}\s*=",
            request,
        )


def test_response_returns_svg_by_region_id():
    contract = load_contract()
    result = compact(
        extract_block(contract, "message", "VectorizationResult")
    )
    response = compact(
        extract_block(contract, "message", "VectorizeResponse")
    )

    assert "string region_id = 1;" in result
    assert "string svg = 2;" in result
    assert "repeated VectorizationResult results = 1;" in response


def test_contract_does_not_use_generic_types():
    contract = load_contract()

    assert "google.protobuf.Any" not in contract
    assert "google.protobuf.Struct" not in contract
    assert not re.search(
        r"^\s*bytes\s+\w+\s*=",
        contract,
        re.MULTILINE,
    )


def test_field_numbers_are_unique_within_each_message():
    contract = load_contract()

    for message_name in EXPECTED_MESSAGES:
        message = extract_block(contract, "message", message_name)
        field_numbers = [
            int(number)
            for number in re.findall(
                r"^\s*(?:optional\s+|repeated\s+)?"
                r"[\w.]+\s+\w+\s*=\s*(\d+)",
                message,
                re.MULTILINE,
            )
        ]

        assert field_numbers
        assert len(field_numbers) == len(set(field_numbers))
        assert all(number > 0 for number in field_numbers)