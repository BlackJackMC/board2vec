from pathlib import Path

from grpc_tools import protoc

import common_pb2
import deepsketch_pb2
import deepsketch_pb2_grpc

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CONTRACTS_ROOT = REPOSITORY_ROOT / "packages" / "contracts"
COMMON_PROTO = CONTRACTS_ROOT / "common.proto"
DEEPSKETCH_PROTO = CONTRACTS_ROOT / "deepsketch.proto"


def test_contract_files_exist():
    assert COMMON_PROTO.is_file()
    assert DEEPSKETCH_PROTO.is_file()


def test_generated_grpc_bindings_expose_service_symbols():
    assert hasattr(deepsketch_pb2_grpc, "DeepSketchServiceStub")
    assert hasattr(deepsketch_pb2_grpc, "DeepSketchServiceServicer")
    assert hasattr(deepsketch_pb2_grpc, "add_DeepSketchServiceServicer_to_server")


def test_optional_vectorization_options_presence():
    unset = deepsketch_pb2.VectorizationOptions()
    assert not unset.HasField("refine")
    assert not unset.HasField("rdp")

    explicit_false = deepsketch_pb2.VectorizationOptions(refine=False, rdp=False)
    assert explicit_false.HasField("refine")
    assert explicit_false.HasField("rdp")
    assert explicit_false.refine is False
    assert explicit_false.rdp is False

    explicit_true = deepsketch_pb2.VectorizationOptions(refine=True, rdp=True)
    assert explicit_true.HasField("refine")
    assert explicit_true.HasField("rdp")
    assert explicit_true.refine is True
    assert explicit_true.rdp is True


def test_request_and_response_round_trip_serialization():
    request = deepsketch_pb2.VectorizeBatchRequest(
        request_id="req-1",
        task_id="task-1",
        board=common_pb2.Board(
            id="board-1",
            data=b"fake-png-bytes",
            extension=".png",
        ),
        regions=[
            deepsketch_pb2.SketchRegion(
                region_id="reg-1",
                bounding_box=common_pb2.BoundingBox(
                    corners=[
                        common_pb2.Point(x=10.0, y=20.0),
                        common_pb2.Point(x=110.0, y=20.0),
                        common_pb2.Point(x=110.0, y=80.0),
                        common_pb2.Point(x=10.0, y=80.0),
                    ]
                ),
            )
        ],
        options=deepsketch_pb2.VectorizationOptions(refine=False),
    )

    decoded_request = deepsketch_pb2.VectorizeBatchRequest()
    decoded_request.ParseFromString(request.SerializeToString())

    assert decoded_request.request_id == "req-1"
    assert decoded_request.task_id == "task-1"
    assert decoded_request.board.HasField("id")
    assert decoded_request.board.id == "board-1"
    assert decoded_request.board.data == b"fake-png-bytes"
    assert decoded_request.board.extension == ".png"
    assert len(decoded_request.regions) == 1
    assert decoded_request.regions[0].region_id == "reg-1"
    assert len(decoded_request.regions[0].bounding_box.corners) == 4
    assert decoded_request.options.HasField("refine")
    assert decoded_request.options.refine is False
    assert not decoded_request.options.HasField("rdp")

    response = deepsketch_pb2.VectorizeBatchResponse(
        request_id="req-1",
        results=[
            deepsketch_pb2.RegionResult(
                region_id="reg-1",
                svg='<svg xmlns="http://www.w3.org/2000/svg"></svg>',
            )
        ],
    )
    decoded_response = deepsketch_pb2.VectorizeBatchResponse()
    decoded_response.ParseFromString(response.SerializeToString())

    assert decoded_response.request_id == "req-1"
    assert len(decoded_response.results) == 1
    assert decoded_response.results[0].region_id == "reg-1"
    assert decoded_response.results[0].svg.startswith("<svg")


def test_proto_compiles_cleanly_with_protoc(tmp_path: Path):
    exit_code = protoc.main(
        [
            "grpc_tools.protoc",
            f"-I{CONTRACTS_ROOT}",
            f"--python_out={tmp_path}",
            f"--grpc_python_out={tmp_path}",
            str(COMMON_PROTO),
            str(DEEPSKETCH_PROTO),
        ]
    )
    assert exit_code == 0
    assert (tmp_path / "common_pb2.py").is_file()
    assert (tmp_path / "deepsketch_pb2.py").is_file()
    assert (tmp_path / "deepsketch_pb2_grpc.py").is_file()
