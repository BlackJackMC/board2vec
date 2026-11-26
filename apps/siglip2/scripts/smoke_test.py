import argparse
import json
import math
import sys
from pathlib import Path

from run_server import REPO_ROOT, SERVICE_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="127.0.0.1:50052")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--sample", default="vid_0001/06480")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output-dir", type=Path, default=SERVICE_DIR / "tests/artifacts/docker")
    args = parser.parse_args()

    sys.path[:0] = [str(SERVICE_DIR / "generated"), str(REPO_ROOT)]
    import grpc
    import siglip2_pb2
    import siglip2_pb2_grpc
    from google.protobuf.json_format import MessageToDict
    from grpc_health.v1 import health_pb2, health_pb2_grpc
    from inference_artifacts import load_sample

    sample = load_sample(args.dataset_root, args.sample)
    request = siglip2_pb2.ClassifyRegionsRequest()
    request.board.id = sample.board.id
    request.board.data = sample.board.data
    request.board.extension = sample.board.extension
    for index, box in enumerate(sample.boxes):
        region = request.regions.add(region_id=str(index))
        for x, y in box.corners:
            region.bounding_box.corners.add(x=x, y=y)

    with grpc.insecure_channel(
        args.target,
        options=[
            ("grpc.max_send_message_length", 16777216),
            ("grpc.max_receive_message_length", 16777216),
        ],
    ) as channel:
        health = health_pb2_grpc.HealthStub(channel).Check(
            health_pb2.HealthCheckRequest(service="board2vec.siglip2.v1.SigLIP2Service"),
            timeout=args.timeout,
        )
        if health.status != health_pb2.HealthCheckResponse.SERVING:
            raise RuntimeError("SigLIP2 is not SERVING.")
        stub = siglip2_pb2_grpc.SigLIP2ServiceStub(channel)
        response = stub.ClassifyRegions(request, timeout=args.timeout)
        expected_ids = [str(index) for index in range(len(sample.boxes))]
        if [item.region_id for item in response.results] != expected_ids:
            raise RuntimeError("Response count, region IDs or order do not match the request.")
        for item in response.results:
            if (
                not item.HasField("region_id")
                or not item.HasField("label")
                or item.label not in (0, 1)
            ):
                raise RuntimeError("Response needs a region ID and a supported label.")
            if not item.HasField("scores") or not all(
                item.scores.HasField(field) and math.isfinite(getattr(item.scores, field))
                for field in ("handwriting", "sketch")
            ):
                raise RuntimeError("Response needs both finite scores.")
        try:
            stub.ClassifyRegions(siglip2_pb2.ClassifyRegionsRequest(), timeout=args.timeout)
        except grpc.RpcError as error:
            if error.code() != grpc.StatusCode.INVALID_ARGUMENT:
                raise
        else:
            raise RuntimeError("Missing board should return INVALID_ARGUMENT.")

    output = args.output_dir.expanduser().resolve() / args.sample
    output.mkdir(parents=True, exist_ok=True)
    (output / "response.pb").write_bytes(response.SerializeToString())
    (output / "response.json").write_text(
        json.dumps(MessageToDict(response, preserving_proto_field_name=True), indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"PASS: health, {len(response.results)} regions and INVALID_ARGUMENT; artifacts: {output}"
    )


if __name__ == "__main__":
    main()
