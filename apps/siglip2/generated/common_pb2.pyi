from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class RegionType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    REGION_TYPE_HANDWRITING: _ClassVar[RegionType]
    REGION_TYPE_SKETCH: _ClassVar[RegionType]
REGION_TYPE_HANDWRITING: RegionType
REGION_TYPE_SKETCH: RegionType

class Point(_message.Message):
    __slots__ = ("x", "y")
    X_FIELD_NUMBER: _ClassVar[int]
    Y_FIELD_NUMBER: _ClassVar[int]
    x: float
    y: float
    def __init__(self, x: _Optional[float] = ..., y: _Optional[float] = ...) -> None: ...

class BoundingBox(_message.Message):
    __slots__ = ("corners",)
    CORNERS_FIELD_NUMBER: _ClassVar[int]
    corners: _containers.RepeatedCompositeFieldContainer[Point]
    def __init__(self, corners: _Optional[_Iterable[_Union[Point, _Mapping]]] = ...) -> None: ...

class Board(_message.Message):
    __slots__ = ("id", "data", "extension")
    ID_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    EXTENSION_FIELD_NUMBER: _ClassVar[int]
    id: str
    data: bytes
    extension: str
    def __init__(self, id: _Optional[str] = ..., data: _Optional[bytes] = ..., extension: _Optional[str] = ...) -> None: ...

class Task(_message.Message):
    __slots__ = ("id", "board_id")
    ID_FIELD_NUMBER: _ClassVar[int]
    BOARD_ID_FIELD_NUMBER: _ClassVar[int]
    id: str
    board_id: str
    def __init__(self, id: _Optional[str] = ..., board_id: _Optional[str] = ...) -> None: ...
