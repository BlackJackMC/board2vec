import grpc

import craft_pb2
import craft_pb2_grpc
from app.use_cases.detect_regions import DetectRegions


class CraftDetectionServicer(craft_pb2_grpc.CraftDetectionServiceServicer):
    def __init__(self, use_case: DetectRegions) -> None:
        self._use_case = use_case

    def Detect(self, request, context):
        try:
            boxes = self._use_case.execute(request.image_id)

            response = craft_pb2.DetectResponse()

            for box in boxes:
                proto_box = response.boxes.add()

                for x, y in box.corners:
                    point = proto_box.corners.add()
                    point.x = x
                    point.y = y

            return response

        except ValueError as error:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                str(error),
            )

        except FileNotFoundError as error:
            context.abort(
                grpc.StatusCode.NOT_FOUND,
                str(error),
            )

        except Exception:  # noqa: BLE001
            context.abort(
                grpc.StatusCode.INTERNAL,
                "An internal error occurred.",
            )
