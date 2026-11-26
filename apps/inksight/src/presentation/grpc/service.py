import grpc
import inksight_pb2_grpc

from ...app.use_cases.vectorize_handwriting import InvalidVectorizationRequestError, ResourceLimitExceededError, VectorizeHandwritingUseCase

from .mapper import to_domain_regions, to_proto_response


class InkSightGrpcService(inksight_pb2_grpc.InkSightServiceServicer):
    def __init__(self, use_case: VectorizeHandwritingUseCase) -> None:
        self._use_case = use_case

    def Vectorize(self, request, context):
        try:
            regions = to_domain_regions(request)
        except ValueError as exc:
            return context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))

        try:
            results = self._use_case.execute(request.image_id, regions)
        except InvalidVectorizationRequestError as exc:
            return context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except FileNotFoundError:
            return context.abort(grpc.StatusCode.NOT_FOUND, "Image not found")
        except ResourceLimitExceededError as exc:
            return context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))

        return to_proto_response(results)