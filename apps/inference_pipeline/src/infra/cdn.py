from datetime import datetime, timezone
import hashlib
import hmac
import os
from urllib.parse import quote, urlparse

import httpx

from app.dtos.cdn import CdnDownloadResultDTO, CdnUploadResultDTO
from app.interfaces.cdn_storage import CdnStorageGateway

DEFAULT_CDN_ENDPOINT = "http://localhost:3900"
DEFAULT_CDN_REGION = "garage"
DEFAULT_CDN_BUCKET = "board2vec"
DEFAULT_CDN_ACCESS_KEY = "GK0123456789abcdef01234567"
DEFAULT_CDN_SECRET_KEY = (
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
)


def _hmac_sha256(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def _signing_key(secret_key: str, date_stamp: str, region: str, service: str = "s3") -> bytes:
    k_date = _hmac_sha256(f"AWS4{secret_key}".encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, service)
    return _hmac_sha256(k_service, "aws4_request")


class GarageCdnStorage(CdnStorageGateway):
    def __init__(
        self,
        endpoint: str | None = None,
        *,
        bucket: str | None = None,
        region: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.endpoint = (endpoint or os.getenv("CDN_ENDPOINT", DEFAULT_CDN_ENDPOINT)).rstrip("/")
        self.bucket = bucket or os.getenv("CDN_BUCKET", DEFAULT_CDN_BUCKET)
        self.region = region or os.getenv("CDN_REGION", DEFAULT_CDN_REGION)
        self.access_key = access_key or os.getenv("CDN_ACCESS_KEY", DEFAULT_CDN_ACCESS_KEY)
        self.secret_key = secret_key or os.getenv("CDN_SECRET_KEY", DEFAULT_CDN_SECRET_KEY)
        self.timeout = timeout
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout)

    def _sign_headers(
        self,
        *,
        method: str,
        canonical_uri: str,
        payload: bytes,
        content_type: str | None = None,
    ) -> dict[str, str]:
        now = datetime.now(timezone.utc)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = now.strftime("%Y%m%d")
        payload_hash = hashlib.sha256(payload).hexdigest()
        host = urlparse(self.endpoint).netloc

        headers_to_sign: dict[str, str] = {
            "host": host,
            "x-amz-content-sha256": payload_hash,
            "x-amz-date": amz_date,
        }
        if content_type is not None:
            headers_to_sign["content-type"] = content_type

        sorted_keys = sorted(headers_to_sign)
        canonical_headers = "".join(f"{key}:{headers_to_sign[key]}\n" for key in sorted_keys)
        signed_headers = ";".join(sorted_keys)

        canonical_request = "\n".join(
            [
                method,
                canonical_uri,
                "",
                canonical_headers,
                signed_headers,
                payload_hash,
            ]
        )
        credential_scope = f"{date_stamp}/{self.region}/s3/aws4_request"
        string_to_sign = "\n".join(
            [
                "AWS4-HMAC-SHA256",
                amz_date,
                credential_scope,
                hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
            ]
        )

        signature = hmac.new(
            _signing_key(self.secret_key, date_stamp, self.region),
            string_to_sign.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        authorization = (
            f"AWS4-HMAC-SHA256 Credential={self.access_key}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        )

        request_headers = {
            "x-amz-content-sha256": payload_hash,
            "x-amz-date": amz_date,
            "Authorization": authorization,
        }
        if content_type is not None:
            request_headers["Content-Type"] = content_type
        return request_headers

    def _object_url(self, key: str) -> tuple[str, str]:
        normalized_key = key.lstrip("/")
        quoted_key = quote(normalized_key, safe="/-_.~")
        canonical_uri = f"/{self.bucket}/{quoted_key}"
        return f"{self.endpoint}{canonical_uri}", canonical_uri

    def upload_object(
        self,
        key: str,
        data: bytes,
        content_type: str,
    ) -> CdnUploadResultDTO:
        if not key:
            raise ValueError("Object key is required to upload to CDN")

        normalized_key = key.lstrip("/")
        url, canonical_uri = self._object_url(normalized_key)
        headers = self._sign_headers(
            method="PUT",
            canonical_uri=canonical_uri,
            payload=data,
            content_type=content_type,
        )

        response = self._client.put(url, content=data, headers=headers)
        response.raise_for_status()

        return CdnUploadResultDTO(
            bucket=self.bucket,
            key=normalized_key,
            url=url,
            content_type=content_type,
        )

    def download_object(self, key: str) -> CdnDownloadResultDTO:
        if not key:
            raise ValueError("Object key is required to download from CDN")

        normalized_key = key.lstrip("/")
        url, canonical_uri = self._object_url(normalized_key)
        headers = self._sign_headers(
            method="GET",
            canonical_uri=canonical_uri,
            payload=b"",
        )

        response = self._client.get(url, headers=headers)
        response.raise_for_status()

        return CdnDownloadResultDTO(
            bucket=self.bucket,
            key=normalized_key,
            data=response.content,
            content_type=response.headers.get("content-type"),
        )

    def delete_object(self, key: str) -> None:
        if not key:
            raise ValueError("Object key is required to delete from CDN")

        normalized_key = key.lstrip("/")
        url, canonical_uri = self._object_url(normalized_key)
        headers = self._sign_headers(
            method="DELETE",
            canonical_uri=canonical_uri,
            payload=b"",
        )

        response = self._client.delete(url, headers=headers)
        if response.status_code != 404:
            response.raise_for_status()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "GarageCdnStorage":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
