import base64
import unittest
from copy import deepcopy
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator, ValidationError
from openapi_spec_validator import validate as validate_openapi_spec

CONTRACT_PATH = (
    Path(__file__).resolve().parents[3]
    / "packages/contracts/siglip2/siglip2.openai.yml"
)


class SigLIP2ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))
        cls.operation = cls.contract["paths"]["/classifications"]["post"]
        cls.request_media = cls.operation["requestBody"]["content"]["application/json"]
        cls.schemas = cls.contract["components"]["schemas"]

    def validate_schema(self, name, payload):
        validator = Draft202012Validator(
            {
                "$ref": f"#/components/schemas/{name}",
                "components": {"schemas": self.schemas},
            },
            format_checker=Draft202012Validator.FORMAT_CHECKER,
        )
        validator.validate(payload)

    def test_openapi_spec_is_valid(self):
        validate_openapi_spec(self.contract)

    def test_request_example_is_valid(self):
        payload = self.request_media["example"]
        self.validate_schema("ClassificationRequest", payload)
        image_data = base64.b64decode(payload["image"]["data"], validate=True)
        self.assertTrue(image_data.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_request_rejects_invalid_payloads(self):
        invalid_cases = (
            "missing image",
            "unrecognized media type",
            "invalid base64 characters",
            "empty batch",
            "oversized batch",
            "invalid region id characters",
            "oversized region id",
            "three corners",
            "duplicate corner",
            "negative coordinate",
            "coordinate at exclusive max",
            "extra field",
        )
        for case in invalid_cases:
            with self.subTest(case=case):
                payload = deepcopy(self.request_media["example"])
                region = payload["regions"][0]

                if case == "missing image":
                    del payload["image"]
                elif case == "unrecognized media type":
                    payload["image"]["content_type"] = "image/gif"
                elif case == "invalid base64 characters":
                    payload["image"]["data"] = "not base64"
                elif case == "empty batch":
                    payload["regions"] = []
                elif case == "oversized batch":
                    payload["regions"] = [region] * 65
                elif case == "invalid region id characters":
                    region["region_id"] = "region 1!"
                elif case == "oversized region id":
                    region["region_id"] = "a" * 65
                elif case == "three corners":
                    region["corners"].pop()
                elif case == "duplicate corner":
                    region["corners"][1] = region["corners"][0]
                elif case == "negative coordinate":
                    region["corners"][0]["x"] = -1
                elif case == "coordinate at exclusive max":
                    region["corners"][0]["x"] = 4096
                elif case == "extra field":
                    region["unexpected"] = True

                with self.assertRaises(ValidationError):
                    self.validate_schema("ClassificationRequest", payload)

    def test_result_matches_the_two_label_schema(self):
        example = self.schemas["ClassificationResponse"]["properties"]["results"]["example"]
        self.validate_schema("ClassificationResponse", {"results": example})

        invalid_changes = (
            {"label": "unknown"},
            {"label": 0},
            {"scores": {"handwriting": 1.1, "sketch": 0.0}},
            {"scores": {"handwriting": -0.1, "sketch": 0.0}},
            {"scores": {"handwriting": 0.8}},
            {"unexpected": True},
        )
        for change in invalid_changes:
            with self.subTest(change=change), self.assertRaises(ValidationError):
                self.validate_schema("ClassificationResponse", {"results": [example[0] | change]})

    def test_documented_errors_use_problem_details(self):
        responses = self.operation["responses"]
        self.assertEqual(set(responses), {"200", "400", "413", "415", "422", "500", "503"})

        for code in sorted(set(responses) - {"200"}):
            with self.subTest(code=code):
                response_name = responses[code]["$ref"].split("/")[-1]
                response = self.contract["components"]["responses"][response_name]
                schema = response["content"]["application/problem+json"]["schema"]
                self.assertEqual(schema["$ref"], "#/components/schemas/ProblemDetails")

                self.validate_schema(
                    "ProblemDetails",
                    {
                        "type": "about:blank",
                        "title": "Example problem",
                        "status": int(code),
                    },
                )

                with self.assertRaises(ValidationError):
                 self.validate_schema(
                     "ProblemDetails",
                     {
                         "type": "about:blank",
                         "title": "Example problem",
                         "status": 200,  # Vi phạm minimum: 400 của ProblemDetails
                     },
                 )
                