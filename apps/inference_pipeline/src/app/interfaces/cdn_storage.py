from abc import ABC, abstractmethod

from app.dtos.cdn import CdnDownloadResultDTO, CdnUploadResultDTO


class CdnStorageGateway(ABC):
    @abstractmethod
    def upload_object(
        self,
        key: str,
        data: bytes,
        content_type: str,
    ) -> CdnUploadResultDTO:
        raise NotImplementedError

    @abstractmethod
    def download_object(self, key: str) -> CdnDownloadResultDTO:
        raise NotImplementedError

    @abstractmethod
    def delete_object(self, key: str) -> None:
        raise NotImplementedError
