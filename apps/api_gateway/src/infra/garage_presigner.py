from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import os
from urllib.parse import quote, urlencode, urlparse

DEFAULT_CDN_ENDPOINT = "http://localhost:3900"
DEFAULT_CDN_REGION = "garage"
DEFAULT_CDN_BUCKET = "board2vec"
DEFAULT_CDN_ACCESS_KEY = "GK0123456789abcdef01234567"
DEFAULT_CDN_SECRET_KEY = (
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
)
DEFAULT_PRESIGN_EXPIRES_SECONDS = 300
MAX_PRESIGN_EXPIRES_SECONDS = 604800


def _hmac_sha256(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def _signing_key(secret_key: str, date_stamp: str, region: str, service: str = "s3") -> bytes:
    k_date = _hmac_sha256(f"AWS4{secret_key}".encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, service)
    return _hmac_sha256(k_service, "aws4_request")


class GaragePresigner:
    """Generates AWS SigV4 presigned URLs for Garage S3-compatible object storage."""

    def __init__(
        self,
        endpoint: str | None = None,
        *,
        bucket: str | None = None,
        region: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        uploads_prefix: str = "uploads",
        results_prefix: str = "results",
        expires_in: int = DEFAULT_PRESIGN_EXPIRES_SECONDS,
    ) -> None:
        resolved_endpoint = (
            endpoint
            or os.getenv("CDN_PUBLIC_ENDPOINT")
            or os.getenv("CDN_ENDPOINT", DEFAULT_CDN_ENDPOINT)
        )
        self.endpoint = resolved_endpoint.rstrip("/")
        self.bucket = bucket or os.getenv("CDN_BUCKET", DEFAULT_CDN_BUCKET)
        self.region = region or os.getenv("CDN_REGION", DEFAULT_CDN_REGION)
        self.access_key = access_key or os.getenv("CDN_ACCESS_KEY", DEFAULT_CDN_ACCESS_KEY)
        self.secret_key = secret_key or os.getenv("CDN_SECRET_KEY", DEFAULT_CDN_SECRET_KEY)
        self.uploads_prefix = uploads_prefix.strip("/")
        self.results_prefix = results_prefix.strip("/")
        self.expires_in = max(1, min(int(expires_in), MAX_PRESIGN_EXPIRES_SECONDS))

    def upload_key(self, board_id: str) -> str:
        return f"{self.uploads_prefix}/{board_id}" if self.uploads_prefix else board_id

    def result_key(self, board_id: str) -> str:
        return f"{self.results_prefix}/{board_id}.svg" if self.results_prefix else f"{board_id}.svg"

    def result_object_url(self, board_id: str) -> str:
        key = self.result_key(board_id)
        quoted_key = quote(key.lstrip("/"), safe="/-_.~")
        return f"{self.endpoint}/{self.bucket}/{quoted_key}"

    def presign_upload(self, board_id: str, *, expires_in: int | None = None) -> tuple[str, int]:
        ttl = self._clamp_ttl(expires_in)
        url = self._presign(method="PUT", key=self.upload_key(board_id), expires_in=ttl)
        return url, ttl

    def presign_download(self, board_id: str, *, expires_in: int | None = None) -> tuple[str, int]:
        ttl = self._clamp_ttl(expires_in)
        url = self._presign(method="GET", key=self.result_key(board_id), expires_in=ttl)
        return url, ttl

    def _clamp_ttl(self, expires_in: int | None) -> int:
        raw = self.expires_in if expires_in is None else int(expires_in)
        return max(1, min(raw, MAX_PRESIGN_EXPIRES_SECONDS))

    def _presign(
        self,
        *,
        method: str,
        key: str,
        expires_in: int,
        now: datetime | None = None,
    ) -> str:
        timestamp = now or datetime.now(timezone.utc)
        amz_date = timestamp.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = timestamp.strftime("%Y%m%d")

        parsed = urlparse(self.endpoint)
        host = parsed.netloc
        quoted_key = quote(key.lstrip("/"), safe="/-_.~")
        canonical_uri = f"/{self.bucket}/{quoted_key}"
        credential_scope = f"{date_stamp}/{self.region}/s3/aws4_request"

        query_params = [
            ("X-Amz-Algorithm", "AWS4-HMAC-SHA256"),
            ("X-Amz-Credential", f"{self.access_key}/{credential_scope}"),
            ("X-Amz-Date", amz_date),
            ("X-Amz-Expires", str(expires_in)),
            ("X-Amz-SignedHeaders", "host"),
        ]
        canonical_querystring = urlencode(query_params, quote_via=quote)
        canonical_headers = f"host:{host}\n"
        canonical_request = "\n".join(
            [
                method,
                canonical_uri,
                canonical_querystring,
                canonical_headers,
                "host",
                "UNSIGNED-PAYLOAD",
            ]
        )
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

        return f"{self.endpoint}{canonical_uri}?{canonical_querystring}&X-Amz-Signature={signature}"
