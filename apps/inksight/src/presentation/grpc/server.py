from concurrent.futures import ThreadPoolExecutor

import grpc
import inksight_pb2_grpc

from .service import InkSightGrpcService


def create_server(use_case, address: str):
    server = grpc.server(ThreadPoolExecutor(max_workers=2))
    inksight_pb2_grpc.add_InkSightServiceServicer_to_server(
        InkSightGrpcService(use_case),
        server,
    )
    port = server.add_insecure_port(address)
    return server, port