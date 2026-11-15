"""Tests for the CRAFT OpenAPI contract"""

from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator, FormatChecker


SPEC_PATH = Path(__file__).resolve().parents[1] / "craft.openapi.yaml"
SPEC = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))


def validator_for(schema_name):
    return Draft202012Validator(
        {
            "$ref": f"#/components/schemas/{schema_name}",
            "components": SPEC["components"],
        },
        format_checker=FormatChecker(),
    )


def test_contract_structure():
    assert SPEC["openapi"] == "3.2.0"

    endpoint = SPEC["paths"]["/detections"]["post"]

    assert endpoint["requestBody"]["content"]["application/json"]["schema"]["$ref"] == (
        "#/components/schemas/DetectionRequest"
    )
    assert {"200", "404", "422", "500"} <= set(endpoint["responses"])


@pytest.mark.parametrize(
    "payload",
    [
        {"image_id": "frame_001"},
        {"image_url": "https://cdn.example.com/frames/frame_001.png"},
    ],
)
def test_valid_requests(payload):
    validator_for("DetectionRequest").validate(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"image_id": ""},
        {
            "image_id": "frame_001",
            "image_url": "https://cdn.example.com/a.png",
        },
        {"image_base64": "abc"},
        {"image_url": "http://cdn.example.com/a.png"},
        {"image_url": "file:///tmp/a.png"},
        {"image_url": 123},
        {"image_id": "frame_001", "extra": "not-allowed"},
    ],
)
def test_invalid_requests(payload):
    assert not validator_for("DetectionRequest").is_valid(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {"boxes": []},
        {
            "boxes": [
                [[100, 120], [420, 120], [420, 170], [100, 170]]
            ]
        },
    ],
)
def test_valid_responses(payload):
    validator_for("DetectionResponse").validate(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"boxes": [[[0, 0], [1, 0], [1, 1]]]},
        {"boxes": [[[0, 0], [1, 0], [1, 1], [0]]]},
        {"boxes": [[[0, 0], [1, 0], [1, 1], ["x", 1]]]},
        {"boxes": [], "extra": "not-allowed"},
    ],
)
def test_invalid_responses(payload):
    assert not validator_for("DetectionResponse").is_valid(payload)


def test_documented_examples_match_schemas():
    operation = SPEC["paths"]["/detections"]["post"]

    request_examples = operation["requestBody"]["content"]["application/json"]["examples"]

    for example in request_examples.values():
        validator_for("DetectionRequest").validate(example["value"])

    response_example = (
        operation["responses"]["200"]["content"]["application/json"]["example"]
    )
    validator_for("DetectionResponse").validate(response_example)
