from pathlib import Path
from typing import Any

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = REPOSITORY_ROOT / "packages" / "contracts" / "inksight.asyncapi.yml"

ALLOWED_FORMATS = {
    "date-time",
    "double",
    "error-code",
    "event-type",
    "plain-text",
    "semver",
    "svg",
    "uuid",
}

EXPECTED_ERROR_CODES = {
    "IMAGE_NOT_FOUND",
    "INVALID_REGION",
    "UNPROCESSABLE_IMAGE",
    "DEPENDENCY_UNAVAILABLE",
    "INFERENCE_TIMEOUT",
    "INTERNAL_ERROR",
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


def test_contract_declares_asyncapi_31():
    contract = load_contract()

    assert contract["asyncapi"] == "3.1.0"
    assert "openapi" not in contract
    assert "paths" not in contract


def test_vectorization_channels_are_declared():
    channels = load_contract()["channels"]
    expected_addresses = {
        "vectorizationRequested": "inksight.vectorization.requested",
        "vectorizationCompleted": "inksight.vectorization.completed",
        "vectorizationFailed": "inksight.vectorization.failed",
    }

    assert set(channels) == set(expected_addresses)

    for channel_name, address in expected_addresses.items():
        assert channels[channel_name]["address"] == address


def test_inksight_receives_requests_and_sends_outcomes():
    operations = load_contract()["operations"]
    expected_operations = {
        "consumeVectorizationRequest": (
            "receive",
            "#/channels/vectorizationRequested",
        ),
        "publishVectorizationCompleted": (
            "send",
            "#/channels/vectorizationCompleted",
        ),
        "publishVectorizationFailed": (
            "send",
            "#/channels/vectorizationFailed",
        ),
    }

    assert set(operations) == set(expected_operations)

    for operation_name, (action, channel_ref) in expected_operations.items():
        operation = operations[operation_name]

        assert operation["action"] == action
        assert operation["channel"]["$ref"] == channel_ref


def test_all_local_references_resolve():
    contract = load_contract()

    for node in walk(contract):
        reference = node.get("$ref")

        if reference is None:
            continue

        assert reference.startswith("#/")

        target = contract
        for segment in reference[2:].split("/"):
            segment = segment.replace("~1", "/").replace("~0", "~")
            target = target[segment]

        assert target is not None


def test_messages_use_json_and_correlation_id():
    messages = load_contract()["components"]["messages"]

    assert set(messages) == {
        "VectorizationRequested",
        "VectorizationCompleted",
        "VectorizationFailed",
    }

    for message in messages.values():
        assert message["contentType"] == "application/json"
        assert message["correlationId"]["location"] == ("$message.header#/correlation-id")

        amqp = message["bindings"]["amqp"]
        assert amqp["bindingVersion"] == "0.3.0"
        assert isinstance(amqp["messageType"], str)


def test_amqp_bindings_are_current_and_messages_are_persistent():
    contract = load_contract()

    for node in walk(contract):
        binding_version = node.get("bindingVersion")

        if binding_version is not None:
            assert binding_version == "0.3.0"

    operations = contract["operations"]

    for operation in operations.values():
        assert operation["bindings"]["amqp"]["deliveryMode"] == 2

    assert operations["consumeVectorizationRequest"]["bindings"]["amqp"]["ack"] is True


def test_request_uses_image_id_and_never_embeds_image_data():
    schemas = load_contract()["components"]["schemas"]
    request = schemas["VectorizationRequestedPayload"]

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


def test_request_and_completed_event_batch_limits_match():
    schemas = load_contract()["components"]["schemas"]
    regions = schemas["VectorizationRequestedPayload"]["properties"]["regions"]
    results = schemas["VectorizationCompletedPayload"]["properties"]["results"]

    assert regions["minItems"] == results["minItems"] == 1
    assert regions["maxItems"] == results["maxItems"] == 64


def test_event_headers_are_strict_and_correlatable():
    schemas = load_contract()["components"]["schemas"]
    header_names = {
        "VectorizationRequestedHeaders",
        "VectorizationCompletedHeaders",
        "VectorizationFailedHeaders",
    }
    expected_required = {
        "message-id",
        "correlation-id",
        "trace-id",
        "event-type",
        "schema-version",
        "occurred-at",
    }

    for header_name in header_names:
        headers = schemas[header_name]

        assert headers["additionalProperties"] is False
        assert set(headers["required"]) == expected_required
        assert set(headers["properties"]) == expected_required
        assert headers["properties"]["message-id"]["format"] == "uuid"
        assert headers["properties"]["correlation-id"]["format"] == "uuid"
        assert headers["properties"]["trace-id"]["format"] == "uuid"
        assert headers["properties"]["occurred-at"]["format"] == "date-time"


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


def test_completed_event_returns_svg_results():
    schemas = load_contract()["components"]["schemas"]
    completed = schemas["VectorizationCompletedPayload"]
    result = schemas["VectorizationResult"]

    assert {"image_id", "results", "completed_at"} <= set(completed["required"])

    svg = result["properties"]["svg"]

    assert svg["type"] == "string"
    assert svg["format"] == "svg"
    assert svg["contentMediaType"] == "image/svg+xml"


def test_failed_event_has_structured_retry_information():
    schemas = load_contract()["components"]["schemas"]
    failed = schemas["VectorizationFailedPayload"]

    assert {
        "image_id",
        "error_code",
        "error_message",
        "retryable",
        "failed_at",
    } <= set(failed["required"])

    error_codes = set(failed["properties"]["error_code"]["enum"])

    assert "INVALID_REQUEST" not in error_codes
    assert error_codes == EXPECTED_ERROR_CODES
    assert failed["properties"]["retryable"]["type"] == "boolean"

    failed_regions = failed["properties"]["failed_region_ids"]

    assert "failed_region_ids" not in failed["required"]
    assert failed_regions["description"].startswith("Optional ")


def test_vectorization_batch_is_all_or_nothing():
    schemas = load_contract()["components"]["schemas"]
    request_description = schemas["VectorizationRequestedPayload"]["description"].lower()
    completed_description = schemas["VectorizationCompletedPayload"]["description"].lower()
    failed_description = schemas["VectorizationFailedPayload"]["description"].lower()

    assert "complete batch fails" in request_description
    assert "partial results are not published" in completed_description
    assert "complete batch is considered failed" in failed_description
