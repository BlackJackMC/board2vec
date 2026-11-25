from infra.grpc.generated import common_pb2
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType


def to_proto_bounding_box(box: BoundingBox) -> common_pb2.BoundingBox:
    return common_pb2.BoundingBox(
        corners=[common_pb2.Point(x=float(x), y=float(y)) for x, y in box.corners]
    )


def from_proto_bounding_box(proto_box: common_pb2.BoundingBox) -> BoundingBox:
    return BoundingBox([(point.x, point.y) for point in proto_box.corners])


def to_proto_board(board: Board) -> common_pb2.Board:
    if board.id is not None:
        return common_pb2.Board(
            id=board.id,
            data=board.data,
            extension=board.extension,
        )
    return common_pb2.Board(
        data=board.data,
        extension=board.extension,
    )


def from_proto_region_type(proto_label: int) -> RegionType:
    if proto_label == common_pb2.REGION_TYPE_HANDWRITING:
        return RegionType.HANDWRITING
    if proto_label == common_pb2.REGION_TYPE_SKETCH:
        return RegionType.SKETCH
    raise ValueError(f"Unsupported RegionType proto value: {proto_label}")
