import base64
from copy import deepcopy
from pathlib import Path
import unittest

from jsonschema import Draft7Validator, ValidationError
import yaml

ROOT = Path(__file__).resolve().parents[3]
CONTRACT = ROOT / "packages/contracts/siglip2.yml"
IMAGE = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000008000000080800000000e164e157"
        "0000001249444154789c63f8ffff3f030388a08c0100b9e22fd1707ed1"
        "0000000049454e44ae426082"
    )
).decode()
REQUEST = {
    "image": {"format": "IMAGE_FORMAT_PNG", "data": IMAGE},
    "regions": [
        {"region_id": "0", "box": {"x": 0.0, "y": 0.0, "w": 3.5, "h": 7.0}},
        {"region_id": "1", "box": {"x": 4.0, "y": 0.0, "w": 3.0, "h": 7.0}},
    ],
}
RESPONSE = {"results": [
    {"region_id": "0", "label": "REGION_TYPE_HANDWRITING",
     "scores": {"handwriting": 0.9, "sketch": 0.1}},
    {"region_id": "1", "label": "REGION_TYPE_SKETCH",
     "scores": {"handwriting": 0.1, "sketch": 0.9}},
]}


class SigLIP2ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = yaml.safe_load(CONTRACT.read_text())

    def validate(self, name, payload):
        Draft7Validator(
            {"$ref": f"#/components/schemas/{name}", "components": self.doc["components"]},
            format_checker=Draft7Validator.FORMAT_CHECKER,
        ).validate(payload)

    def test_unary_operation_references_resolve(self):
        self.assertEqual(self.doc["protocol"], "grpc")
        self.assertTrue((CONTRACT.parent / self.doc["contract"]).is_file())
        operation = self.doc["operations"]["classifyRegions"]
        self.assertEqual(operation["method"], "ClassifyRegions")
        self.assertEqual(operation["type"], "unary")

        def walk(value):
            if isinstance(value, dict):
                if "$ref" in value:
                    target = self.doc
                    for part in value["$ref"].removeprefix("#/").split("/"):
                        target = target[part]
                for child in value.values():
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)

        walk(self.doc)

    def test_schemas_are_strict_and_bounded(self):
        for name, schema in self.doc["components"]["schemas"].items():
            with self.subTest(schema=name):
                Draft7Validator.check_schema(schema)
                if schema["type"] == "object":
                    self.assertFalse(schema["additionalProperties"])
                    self.assertEqual(set(schema["required"]), set(schema["properties"]))
                    fields = schema["properties"].values()
                else:
                    fields = [schema]
                for field in fields:
                    if "$ref" in field:
                        continue
                    if field["type"] == "string":
                        for key in ("format", "minLength", "maxLength"):
                            self.assertIn(key, field)
                    if field["type"] == "array":
                        for key in ("minItems", "maxItems"):
                            self.assertIn(key, field)

    def test_valid_request_and_response(self):
        self.validate("ClassifyRegionsRequest", REQUEST)
        self.validate("ClassifyRegionsResponse", RESPONSE)
        self.assertTrue(base64.b64decode(IMAGE, validate=True).startswith(b"\x89PNG"))

    def test_invalid_inputs(self):
        cases = [
            ("image", None), ("regions", []), ("regions", REQUEST["regions"] * 33),
        ]
        for field, value in cases:
            invalid = deepcopy(REQUEST)
            invalid[field] = value
            with self.subTest(field=field), self.assertRaises(ValidationError):
                self.validate("ClassifyRegionsRequest", invalid)

        for field, value in (
            ("data", ""), ("data", "not base64"), ("format", "IMAGE_FORMAT_UNSPECIFIED"),
        ):
            invalid = deepcopy(REQUEST)
            invalid["image"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValidationError):
                self.validate("ClassifyRegionsRequest", invalid)

    def test_invalid_regions(self):
        for field, value in (("x", -4097), ("y", 4097), ("w", 0), ("h", -1)):
            invalid = deepcopy(REQUEST)
            invalid["regions"][0]["box"][field] = value
            with self.subTest(field=field), self.assertRaises(ValidationError):
                self.validate("ClassifyRegionsRequest", invalid)
        for region_id in ("", "has spaces", "x" * 65):
            invalid = deepcopy(REQUEST)
            invalid["regions"][0]["region_id"] = region_id
            with self.subTest(region_id=region_id), self.assertRaises(ValidationError):
                self.validate("ClassifyRegionsRequest", invalid)

    def test_required_fields_and_unknown_properties(self):
        for name, example in (("ClassifyRegionsRequest", REQUEST),
                              ("ClassifyRegionsResponse", RESPONSE)):
            for field in example:
                invalid = deepcopy(example)
                del invalid[field]
                with self.subTest(message=name, missing=field), self.assertRaises(ValidationError):
                    self.validate(name, invalid)
            invalid = deepcopy(example)
            invalid["unexpected"] = True
            with self.assertRaises(ValidationError):
                self.validate(name, invalid)

    def test_invalid_labels_and_scores(self):
        for label in (None, 0, 99, "UNKNOWN", "REGION_TYPE_UNSPECIFIED"):
            invalid = deepcopy(RESPONSE)
            if label is None:
                del invalid["results"][0]["label"]
            else:
                invalid["results"][0]["label"] = label
            with self.subTest(label=label), self.assertRaises(ValidationError):
                self.validate("ClassifyRegionsResponse", invalid)
        for scores in ({"handwriting": 0.5}, {"handwriting": -0.1, "sketch": 1.1}):
            invalid = deepcopy(RESPONSE)
            invalid["results"][0]["scores"] = scores
            with self.subTest(scores=scores), self.assertRaises(ValidationError):
                self.validate("ClassifyRegionsResponse", invalid)

    def test_statuses_are_explicit(self):
        statuses = self.doc["operations"]["classifyRegions"]["statuses"]
        self.assertEqual(set(statuses), {
            "OK", "INVALID_ARGUMENT", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED",
            "CANCELLED", "UNAVAILABLE", "INTERNAL",
        })

    def test_contract_files_have_no_comments(self):
        for path in (CONTRACT, CONTRACT.with_suffix(".proto")):
            for line in path.read_text().splitlines():
                self.assertFalse(line.lstrip().startswith(("#", "//", "/*")))
