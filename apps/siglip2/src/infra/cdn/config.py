import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit


@dataclass(frozen=True)
class CdnConfig:
    endpoint: str
    access_key: str = field(repr=False)
    secret_key: str = field(repr=False)
    bucket: str = "board2vec"
    region: str = "garage"
    download_timeout_seconds: float = 10.0
    max_download_bytes: int = 16777216

    def __post_init__(self) -> None:
        endpoint = urlsplit(self.endpoint)
        if (
            endpoint.scheme not in ("http", "https")
            or not endpoint.hostname
            or endpoint.username
            or endpoint.password
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError(
                "CDN endpoint must be an HTTP(S) storage endpoint without credentials."
            )
        if not all(
            value.strip() for value in (self.access_key, self.secret_key, self.bucket, self.region)
        ):
            raise ValueError("CDN credentials, bucket and region must not be empty.")
        if not math.isfinite(self.download_timeout_seconds) or self.download_timeout_seconds <= 0:
            raise ValueError("CDN download timeout must be finite and positive.")
        if self.max_download_bytes < 1:
            raise ValueError("CDN download byte limit must be positive.")

    @classmethod
    def from_env(cls, environment: Mapping[str, str] | None = None) -> "CdnConfig | None":
        env = os.environ if environment is None else environment
        endpoint = env.get("CDN_ENDPOINT", "")
        if not endpoint:
            return None
        return cls(
            endpoint=endpoint,
            access_key=env.get("CDN_ACCESS_KEY", ""),
            secret_key=env.get("CDN_SECRET_KEY", ""),
            bucket=env.get("CDN_BUCKET", "board2vec"),
            region=env.get("CDN_REGION", "garage"),
            download_timeout_seconds=float(env.get("SIGLIP2_CDN_DOWNLOAD_TIMEOUT_SECONDS", "10")),
            max_download_bytes=int(env.get("SIGLIP2_CDN_MAX_DOWNLOAD_BYTES", "16777216")),
        )
