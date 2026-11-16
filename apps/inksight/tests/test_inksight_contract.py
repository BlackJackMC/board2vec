from pathlib import Path
from typing import Any

import yaml
from openapi_spec_validator import OpenAPIV32SpecValidator

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = REPOSITORY_ROOT / "packages" / "contracts" / "inksight.openapi.yml"

HTTP_METHODS = {"get", "post", "put", "patch", "delete"}

ALLOWED_FORMATS = {
    "double",
    "int32",
    "plain-text",
    "svg",
    "uri-reference",
    "uuid",
}


def load_contract() -> dict[str, Any]:
    with CONTRACT_PATH.open(encoding="utf-8") as contract_file:
        contract = yaml.safe_load(contract_file)

    assert isinstance(contract, dict)
    return contract


def walk(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk(child)


def iter_operations(contract: dict[str, Any]):
    for path_item in contract["paths"].values():
        for method, operation in path_item.items():
            if method in HTTP_METHODS:
                yield operation


def test_contract_declares_openapi_32():
    contract = load_contract()

    assert contract["openapi"] == "3.2.0"


def test_contract_is_valid_openapi_32():
    contract = load_contract()

    OpenAPIV32SpecValidator(contract).validate()


def test_vectorization_operation_is_declared():
    contract = load_contract()

    operation = contract["paths"]["/vectorizations"]["post"]

    assert operation["operationId"] == "vectorizeHandwriting"
    assert operation["requestBody"]["required"] is True


def test_every_operation_has_success_client_and_server_responses():
    operations = list(iter_operations(load_contract()))

    assert operations

    for operation in operations:
        response_codes = operation["responses"]

        assert any(code.startswith("2") for code in response_codes)
        assert any(code.startswith("4") for code in response_codes)
        assert any(code.startswith("5") for code in response_codes)


def test_all_local_component_references_resolve():
    contract = load_contract()

    for node in walk(contract):
        reference = node.get("$ref")

        if reference is None:
            continue

        assert reference.startswith("#/components/")

        target = contract
        for segment in reference[2:].split("/"):
            target = target[segment]

        assert target is not None


def test_request_uses_image_id_and_never_embeds_image_data():
    schemas = load_contract()["components"]["schemas"]
    request = schemas["VectorizationRequest"]

    assert "image_id" in request["required"]
    assert request["properties"]["image_id"]["format"] == "uuid"

    forbidden_fields = {
        "image",
        "image_data",
        "image_bytes",
        "base64",
    }

    assert forbidden_fields.isdisjoint(request["properties"])

    request_formats = {
        node.get("format") for node in walk(request) if isinstance(node.get("format"), str)
    }

    assert request_formats.isdisjoint({"byte", "binary", "base64", "base64url"})


def test_regions_have_exactly_four_ordered_corners():
    schemas = load_contract()["components"]["schemas"]
    corners = schemas["HandwritingRegion"]["properties"]["corners"]

    assert corners["minItems"] == 4
    assert corners["maxItems"] == 4

    description = corners["description"].lower()

    assert "top-left" in description
    assert "top-right" in description
    assert "bottom-right" in description
    assert "bottom-left" in description


def test_request_and_response_batch_limits_match():
    schemas = load_contract()["components"]["schemas"]

    regions = schemas["VectorizationRequest"]["properties"]["regions"]
    results = schemas["VectorizationResponse"]["properties"]["results"]

    assert regions["minItems"] == results["minItems"] == 1
    assert regions["maxItems"] == results["maxItems"] == 64


def test_every_object_schema_is_closed_and_explicit():
    schemas = load_contract()["components"]["schemas"]

    for schema_name, schema in schemas.items():
        if schema.get("type") != "object":
            continue

        assert schema.get("additionalProperties") is False, schema_name

        properties = schema.get("properties")
        assert properties, schema_name

        required = set(schema.get("required", []))

        for field_name, field in properties.items():
            if field_name not in required:
                description = field.get("description", "")

                assert description.startswith("Optional "), (
                    f"{schema_name}.{field_name} must be required "
                    "or explicitly described as optional"
                )


def test_every_string_schema_has_format_and_length_bounds():
    schemas = load_contract()["components"]["schemas"]

    for node in walk(schemas):
        if node.get("type") != "string":
            continue

        assert "format" in node, node
        assert "minLength" in node, node
        assert "maxLength" in node, node


def test_schema_formats_are_known_or_project_defined():
    schemas = load_contract()["components"]["schemas"]

    for node in walk(schemas):
        schema_format = node.get("format")

        if not isinstance(schema_format, str):
            continue

        assert schema_format in ALLOWED_FORMATS, f"Unknown or misspelled format: {schema_format}"


def test_arrays_and_numbers_declare_applicable_boundaries():
    schemas = load_contract()["components"]["schemas"]

    for node in walk(schemas):
        schema_type = node.get("type")

        if not isinstance(schema_type, str):
            continue

        if schema_type == "array":
            assert "minItems" in node, node
            assert "maxItems" in node, node

        elif schema_type in {"number", "integer"}:
            assert "minimum" in node, node

            if "maximum" not in node:
                description = node.get("description", "").lower()

                assert "image" in description, "A dynamic numeric maximum must be explained"


def test_error_responses_use_problem_details():
    contract = load_contract()
    responses = contract["components"]["responses"]

    for response_name, response in responses.items():
        content = response.get("content", {})

        assert "application/problem+json" in content, response_name

        schema = content["application/problem+json"]["schema"]

        assert schema["$ref"] == "#/components/schemas/ProblemDetails"


def test_svg_schema_has_explicit_format_and_media_type():
    schemas = load_contract()["components"]["schemas"]
    svg = schemas["VectorizationResult"]["properties"]["svg"]

    assert svg["type"] == "string"
    assert svg["format"] == "svg"
    assert svg["contentMediaType"] == "image/svg+xml"
