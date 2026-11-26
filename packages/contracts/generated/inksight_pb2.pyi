import common_pb2 as _common_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class HandwritingRegion(_message.Message):
    __slots__ = ("region_id", "bounding_box")
    REGION_ID_FIELD_NUMBER: _ClassVar[int]
    BOUNDING_BOX_FIELD_NUMBER: _ClassVar[int]
    region_id: str
    bounding_box: _common_pb2.BoundingBox
    def __init__(self, region_id: _Optional[str] = ..., bounding_box: _Optional[_Union[_common_pb2.BoundingBox, _Mapping]] = ...) -> None: ...

class VectorizeRequest(_message.Message):
    __slots__ = ("image_id", "regions")
    IMAGE_ID_FIELD_NUMBER: _ClassVar[int]
    REGIONS_FIELD_NUMBER: _ClassVar[int]
    image_id: str
    regions: _containers.RepeatedCompositeFieldContainer[HandwritingRegion]
    def __init__(self, image_id: _Optional[str] = ..., regions: _Optional[_Iterable[_Union[HandwritingRegion, _Mapping]]] = ...) -> None: ...

class VectorizationResult(_message.Message):
    __slots__ = ("region_id", "svg")
    REGION_ID_FIELD_NUMBER: _ClassVar[int]
    SVG_FIELD_NUMBER: _ClassVar[int]
    region_id: str
    svg: str
    def __init__(self, region_id: _Optional[str] = ..., svg: _Optional[str] = ...) -> None: ...

class VectorizeResponse(_message.Message):
    __slots__ = ("results",)
    RESULTS_FIELD_NUMBER: _ClassVar[int]
    results: _containers.RepeatedCompositeFieldContainer[VectorizationResult]
    def __init__(self, results: _Optional[_Iterable[_Union[VectorizationResult, _Mapping]]] = ...) -> None: ...
