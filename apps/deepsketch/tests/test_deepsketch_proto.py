import importlib.util
import re
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PROTO_ROOT = REPOSITORY_ROOT / "packages" / "contracts" / "proto"
PROTO_PATH = PROTO_ROOT / "deepsketch" / "v1" / "deepsketch.proto"


def read_proto() -> str:
    assert PROTO_PATH.is_file(), f"Missing proto contract: {PROTO_PATH}"
    return PROTO_PATH.read_text(encoding="utf-8")


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def parse_blocks(text: str, keyword: str) -> dict[str, str]:
    pattern = re.compile(rf"\b{keyword}\s+(\w+)\s*\{{([^}}]*)\}}", re.DOTALL)
    return {name: body for name, body in pattern.findall(text)}


def parse_message_fields(body: str) -> list[tuple[str, str, str, int]]:
    field_pattern = re.compile(
        r"^\s*(?:(repeated|optional)\s+)?([\w.]+)\s+(\w+)\s*=\s*(\d+)\s*;\s*$"
    )
    fields: list[tuple[str, str, str, int]] = []
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        match = field_pattern.match(line)
        assert match is not None, f"Could not parse message field: {line!r}"
        label, field_type, name, number = match.groups()
        fields.append((label or "", field_type, name, int(number)))
    return fields


def parse_enum_values(body: str) -> dict[str, int]:
    enum_pattern = re.compile(r"^\s*(\w+)\s*=\s*(\d+)\s*;\s*$")
    values: dict[str, int] = {}
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        match = enum_pattern.match(line)
        assert match is not None, f"Could not parse enum value: {line!r}"
        name, number = match.groups()
        values[name] = int(number)
    return values


def test_proto_uses_proto3_and_v1_package():
    text = strip_comments(read_proto())

    assert re.search(r'syntax\s*=\s*"proto3"\s*;', text)
    assert re.search(r"\bpackage\s+deepsketch\.v1\s*;", text)


def test_service_declares_unary_vectorize_batch():
    text = strip_comments(read_proto())
    services = parse_blocks(text, "service")

    assert set(services) == {"DeepSketchService"}

    rpcs = re.findall(
        r"rpc\s+(\w+)\s*\(\s*(stream\s+)?(\w+)\s*\)\s*returns\s*\(\s*(stream\s+)?(\w+)\s*\)\s*;",
        services["DeepSketchService"],
    )
    assert rpcs == [
        ("VectorizeBatch", "", "VectorizeBatchRequest", "", "VectorizeBatchResponse")
    ]


def test_messages_and_fields_match_contract():
    text = strip_comments(read_proto())
    messages = parse_blocks(text, "message")

    expected = {
        "BoardImage": [
            ("optional", "ImageFormat", "format", 1),
            ("optional", "bytes", "data", 2),
        ],
        "AABB": [
            ("optional", "double", "x", 1),
            ("optional", "double", "y", 2),
            ("optional", "double", "w", 3),
            ("optional", "double", "h", 4),
        ],
        "SketchRegion": [
            ("optional", "string", "region_id", 1),
            ("", "AABB", "box", 2),
        ],
        "VectorizationOptions": [
            ("optional", "bool", "refine", 1),
            ("optional", "bool", "rdp", 2),
        ],
        "VectorizeBatchRequest": [
            ("", "string", "request_id", 1),
            ("", "BoardImage", "board", 2),
            ("repeated", "SketchRegion", "regions", 3),
            ("", "VectorizationOptions", "options", 4),
        ],
        "RegionError": [
            ("", "RegionErrorCode", "code", 1),
            ("", "string", "detail", 2),
        ],
        "RegionResult": [
            ("", "string", "region_id", 1),
            ("", "RegionStatus", "status", 2),
            ("", "string", "svg", 3),
            ("", "RegionError", "error", 4),
        ],
        "VectorizeBatchResponse": [
            ("", "string", "request_id", 1),
            ("repeated", "RegionResult", "results", 2),
        ],
    }

    assert set(messages) == set(expected)

    for message_name, expected_fields in expected.items():
        actual_fields = parse_message_fields(messages[message_name])
        assert actual_fields == expected_fields, message_name


def test_field_numbers_are_positive_and_unique_per_message():
    text = strip_comments(read_proto())
    messages = parse_blocks(text, "message")

    for message_name, body in messages.items():
        numbers = [number for _, _, _, number in parse_message_fields(body)]
        assert all(number > 0 for number in numbers), message_name
        assert len(numbers) == len(set(numbers)), f"Duplicate field number in {message_name}"


def test_enums_declare_unspecified_zero_and_expected_values():
    text = strip_comments(read_proto())
    enums = parse_blocks(text, "enum")

    expected = {
        "ImageFormat": {
            "IMAGE_FORMAT_UNSPECIFIED": 0,
            "IMAGE_FORMAT_PNG": 1,
            "IMAGE_FORMAT_JPEG": 2,
        },
        "RegionStatus": {
            "REGION_STATUS_UNSPECIFIED": 0,
            "REGION_STATUS_COMPLETED": 1,
            "REGION_STATUS_FAILED": 2,
        },
        "RegionErrorCode": {
            "REGION_ERROR_CODE_UNSPECIFIED": 0,
            "REGION_ERROR_CODE_INVALID_REGION": 1,
            "REGION_ERROR_CODE_INFERENCE_FAILED": 2,
        },
    }

    assert set(enums) == set(expected)

    for enum_name, expected_values in expected.items():
        actual_values = parse_enum_values(enums[enum_name])
        assert actual_values == expected_values, enum_name
        zero_names = [name for name, number in actual_values.items() if number == 0]
        assert len(zero_names) == 1 and zero_names[0].endswith("_UNSPECIFIED")


def test_proto_compiles_with_grpc_tools_when_available(tmp_path: Path):
    if importlib.util.find_spec("grpc_tools") is None:
        pytest.skip("grpc_tools not installed; install grpcio-tools to verify protoc compilation")

    from grpc_tools import protoc

    exit_code = protoc.main(
        [
            "grpc_tools.protoc",
            f"-I{PROTO_ROOT}",
            f"--python_out={tmp_path}",
            f"--grpc_python_out={tmp_path}",
            str(PROTO_PATH),
        ]
    )
    assert exit_code == 0
    assert (tmp_path / "deepsketch" / "v1" / "deepsketch_pb2.py").is_file()
    assert (tmp_path / "deepsketch" / "v1" / "deepsketch_pb2_grpc.py").is_file()
