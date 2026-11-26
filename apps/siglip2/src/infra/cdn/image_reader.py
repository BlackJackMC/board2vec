import math
import time
from contextlib import closing

import boto3
from app.errors import (
    ImageDownloadTimeoutError,
    ImageDownloadTooLargeError,
    ImageDownloadUnavailableError,
    ImageNotFoundError,
)
from app.interfaces.image_reader import ImageReader
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, ConnectTimeoutError, ReadTimeoutError
from infra.cdn.config import CdnConfig


class GarageImageReader(ImageReader):
    def __init__(self, config: CdnConfig) -> None:
        self._config = config

    def read(self, board_id: str, *, timeout_seconds: float | None = None) -> bytes:
        budget = self._config.download_timeout_seconds
        if timeout_seconds is not None:
            if not math.isfinite(timeout_seconds):
                raise ImageDownloadTimeoutError("Invalid CDN download time budget.")
            budget = min(budget, timeout_seconds)
        if budget <= 0:
            raise ImageDownloadTimeoutError("No time left to download the image.")
        deadline = time.monotonic() + budget

        def remaining() -> float:
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise ImageDownloadTimeoutError("CDN image download timed out.")
            return seconds

        body = None
        try:
            # A per-download client keeps socket timeouts independent across concurrent RPCs.
            session = boto3.session.Session()
            with closing(
                session.client(
                    "s3",
                    endpoint_url=self._config.endpoint,
                    region_name=self._config.region,
                    aws_access_key_id=self._config.access_key,
                    aws_secret_access_key=self._config.secret_key,
                    config=Config(
                        signature_version="s3v4",
                        connect_timeout=remaining(),
                        read_timeout=remaining(),
                        retries={"total_max_attempts": 1},
                        s3={"addressing_style": "path"},
                        response_checksum_validation="when_required",
                    ),
                )
            ) as client:
                response = client.get_object(
                    Bucket=self._config.bucket, Key=f"boards/{board_id}.png"
                )
                body = response["Body"]
                remaining()
                length = response.get("ContentLength")
                if length is not None and length > self._config.max_download_bytes:
                    raise ImageDownloadTooLargeError("CDN image exceeds the download byte limit.")
                if length == 0:
                    return b""
                data = bytearray()
                while True:
                    body.set_socket_timeout(remaining())
                    amount = min(65536, self._config.max_download_bytes - len(data) + 1)
                    chunk = body.read(amount)
                    remaining()
                    data.extend(chunk)
                    if len(data) > self._config.max_download_bytes:
                        raise ImageDownloadTooLargeError(
                            "CDN image exceeds the download byte limit."
                        )
                    if length is not None and len(data) == length:
                        return bytes(data)
                    if len(chunk) < amount:
                        if length is not None and len(data) != length:
                            raise ImageDownloadUnavailableError(
                                "CDN image download was incomplete."
                            )
                        return bytes(data)
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code", "")
            if code in ("NoSuchKey", "NotFound", "404"):
                raise ImageNotFoundError("Image was not found on CDN.") from error
            raise ImageDownloadUnavailableError("CDN could not serve the image.") from error
        except (ConnectTimeoutError, ReadTimeoutError, TimeoutError) as error:
            raise ImageDownloadTimeoutError("CDN image download timed out.") from error
        except (BotoCoreError, OSError) as error:
            raise ImageDownloadUnavailableError("CDN image download failed.") from error
        finally:
            if body is not None:
                body.close()
