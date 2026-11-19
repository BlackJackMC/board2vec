import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
import yaml

PROTO_DIR = Path(__file__).resolve().parents[3] / "packages/contracts"


class SigLIP2GrpcContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory(prefix="siglip2-proto-") as folder:
            descriptor_path = Path(folder) / "contract.pb"
            subprocess.run([
                sys.executable, "-m", "grpc_tools.protoc",
                f"--proto_path={PROTO_DIR}",
                f"--descriptor_set_out={descriptor_path}",
                f"--python_out={folder}",
                f"--grpc_python_out={folder}",
                str(PROTO_DIR / "siglip2.proto"),
            ], check=True, capture_output=True, text=True)
            file_set = descriptor_pb2.FileDescriptorSet.FromString(descriptor_path.read_bytes())
        cls.pool = descriptor_pool.DescriptorPool()
        for descriptor in file_set.file:
            cls.pool.Add(descriptor)
        cls.doc = yaml.safe_load((PROTO_DIR / "siglip2.yml").read_text())

    def message_class(self, name):
        return message_factory.GetMessageClass(
            self.pool.FindMessageTypeByName(f"board2vec.siglip2.v1.{name}")
        )

    def test_unary_service_matches_yaml(self):
        service = self.pool.FindServiceByName(
            f'{self.doc["package"]}.{self.doc["service"]}'
        )
        self.assertEqual(len(service.methods), 1)
        method = service.methods[0]
        operation = self.doc["operations"]["classifyRegions"]
        self.assertEqual(method.name, operation["method"])
        self.assertFalse(method.client_streaming)
        self.assertFalse(method.server_streaming)
        for key, message in (("request", method.input_type), ("response", method.output_type)):
            self.assertEqual(operation[key]["$ref"], f"#/components/schemas/{message.name}")

    def test_yaml_fields_and_enums_match_protobuf(self):
        schemas = self.doc["components"]["schemas"]
        file_descriptor = self.pool.FindFileByName("siglip2.proto")
        for descriptor in file_descriptor.message_types_by_name.values():
            properties = schemas[descriptor.name]["properties"]
            with self.subTest(message=descriptor.name):
                self.assertEqual(set(properties), set(descriptor.fields_by_name))
            for field in descriptor.fields:
                spec = properties[field.name]
                if field.enum_type:
                    allowed = {v.name for v in field.enum_type.values
                               if not v.name.endswith("_UNSPECIFIED")}
                    self.assertEqual(set(spec["enum"]), allowed)
                elif field.message_type:
                    if field.is_repeated:
                        self.assertEqual(spec["type"], "array")
                        spec = spec["items"]
                    self.assertEqual(
                        spec["$ref"], f"#/components/schemas/{field.message_type.name}"
                    )
                else:
                    self.assertTrue(field.has_presence)

    def test_exactly_two_labels_and_zero_presence(self):
        enum = self.pool.FindEnumTypeByName("board2vec.siglip2.v1.RegionType")
        self.assertEqual({v.name: v.number for v in enum.values}, {
            "REGION_TYPE_HANDWRITING": 0, "REGION_TYPE_SKETCH": 1,
        })
        result = self.message_class("RegionClassification")()
        self.assertFalse(result.HasField("label"))
        result.label = 0
        restored = type(result).FromString(result.SerializeToString())
        self.assertTrue(restored.HasField("label"))
        self.assertEqual(restored.label, 0)

    def test_request_round_trip(self):
        request = self.message_class("ClassifyRegionsRequest")()
        request.image.format = 1
        request.image.data = b"\x89PNG\r\n\x1a\n\x00\xff"
        region = request.regions.add(region_id="0")
        region.box.x, region.box.y = 0.0, 0.0
        region.box.w, region.box.h = 10.5, 20.0
        restored = type(request).FromString(request.SerializeToString())
        self.assertEqual(restored, request)
        self.assertTrue(restored.regions[0].box.HasField("x"))
        self.assertTrue(restored.image.HasField("data"))

    def test_response_preserves_order_ids_and_zero_scores(self):
        response = self.message_class("ClassifyRegionsResponse")()
        for region_id, label in (("1", 1), ("0", 0)):
            result = response.results.add(region_id=region_id, label=label)
            result.scores.handwriting = 1.0 - label
            result.scores.sketch = float(label)
        restored = type(response).FromString(response.SerializeToString())
        self.assertEqual(restored, response)
        self.assertEqual([r.region_id for r in restored.results], ["1", "0"])
        self.assertTrue(restored.results[0].scores.HasField("handwriting"))

    def test_unknown_enum_needs_runtime_validation(self):
        result = self.message_class("RegionClassification")(label=99)
        restored = type(result).FromString(result.SerializeToString())
        values = restored.DESCRIPTOR.fields_by_name["label"].enum_type.values
        self.assertNotIn(restored.label, {value.number for value in values})
