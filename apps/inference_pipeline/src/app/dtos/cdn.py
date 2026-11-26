from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CdnUploadResultDTO:
    bucket: str
    key: str
    url: str
    content_type: str = "image/svg+xml"


@dataclass(frozen=True, slots=True)
class CdnDownloadResultDTO:
    bucket: str
    key: str
    data: bytes
    content_type: str | None = None
