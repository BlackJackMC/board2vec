import common_pb2 as _common_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ClassifyRegionsRequest(_message.Message):
    __slots__ = ("board", "regions")
    BOARD_FIELD_NUMBER: _ClassVar[int]
    REGIONS_FIELD_NUMBER: _ClassVar[int]
    board: _common_pb2.Board
    regions: _containers.RepeatedCompositeFieldContainer[Region]
    def __init__(self, board: _Optional[_Union[_common_pb2.Board, _Mapping]] = ..., regions: _Optional[_Iterable[_Union[Region, _Mapping]]] = ...) -> None: ...

class ClassifyRegionsResponse(_message.Message):
    __slots__ = ("results",)
    RESULTS_FIELD_NUMBER: _ClassVar[int]
    results: _containers.RepeatedCompositeFieldContainer[RegionClassification]
    def __init__(self, results: _Optional[_Iterable[_Union[RegionClassification, _Mapping]]] = ...) -> None: ...

class Region(_message.Message):
    __slots__ = ("region_id", "bounding_box")
    REGION_ID_FIELD_NUMBER: _ClassVar[int]
    BOUNDING_BOX_FIELD_NUMBER: _ClassVar[int]
    region_id: str
    bounding_box: _common_pb2.BoundingBox
    def __init__(self, region_id: _Optional[str] = ..., bounding_box: _Optional[_Union[_common_pb2.BoundingBox, _Mapping]] = ...) -> None: ...

class RegionClassification(_message.Message):
    __slots__ = ("region_id", "label", "scores")
    REGION_ID_FIELD_NUMBER: _ClassVar[int]
    LABEL_FIELD_NUMBER: _ClassVar[int]
    SCORES_FIELD_NUMBER: _ClassVar[int]
    region_id: str
    label: _common_pb2.RegionType
    scores: ClassScores
    def __init__(self, region_id: _Optional[str] = ..., label: _Optional[_Union[_common_pb2.RegionType, str]] = ..., scores: _Optional[_Union[ClassScores, _Mapping]] = ...) -> None: ...

class ClassScores(_message.Message):
    __slots__ = ("handwriting", "sketch")
    HANDWRITING_FIELD_NUMBER: _ClassVar[int]
    SKETCH_FIELD_NUMBER: _ClassVar[int]
    handwriting: float
    sketch: float
    def __init__(self, handwriting: _Optional[float] = ..., sketch: _Optional[float] = ...) -> None: ...
