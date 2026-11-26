import unittest
from pathlib import Path

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = REPOSITORY_ROOT / "docs" / "design" / "api.yml"


def load_contract():
    with CONTRACT_PATH.open(encoding="utf-8-sig") as contract_file:
        return yaml.safe_load(contract_file)


class ApiContractTests(unittest.TestCase):
    def test_contract_declares_openapi_32(self):
        self.assertEqual(load_contract()["openapi"], "3.2.0")

    def test_every_operation_has_success_client_and_server_responses(self):
        contract = load_contract()
        operations = [
            operation
            for path_item in contract["paths"].values()
            for method, operation in path_item.items()
            if method in {"get", "post", "put", "patch", "delete"}
        ]

        self.assertTrue(operations)
        for operation in operations:
            codes = operation["responses"]
            self.assertTrue(any(code.startswith("2") for code in codes))
            self.assertTrue(any(code.startswith("4") for code in codes))
            self.assertTrue(any(code.startswith("5") for code in codes))

    def test_all_local_component_references_resolve(self):
        contract = load_contract()

        def walk(value):
            if isinstance(value, dict):
                if "$ref" in value:
                    reference = value["$ref"]
                    self.assertTrue(reference.startswith("#/components/"))
                    target = contract
                    for segment in reference[2:].split("/"):
                        target = target[segment]
                for child in value.values():
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)

        walk(contract)

    def test_schemas_have_consistent_fields_and_expiry(self):
        schemas = load_contract()["components"]["schemas"]
        for name, schema in schemas.items():
            required = set(schema.get("required", []))
            for field_name, field in schema.get("properties", {}).items():
                description = field.get("description", "")
                self.assertTrue(
                    field_name in required or description.startswith("Optional "),
                    f"{name}.{field_name} must be required or explicitly marked optional",
                )
                field_type = field.get("type")
                if field_type == "string" or (
                    isinstance(field_type, list) and "string" in field_type
                ):
                    self.assertIn("format", field, f"{name}.{field_name}")
        self.assertEqual(
            schemas["PresignResponse"]["properties"]["expires_in"]["maximum"], 604800
        )
        self.assertEqual(
            schemas["DownloadResponse"]["properties"]["expires_in"]["maximum"], 604800
        )


if __name__ == "__main__":
    unittest.main()
