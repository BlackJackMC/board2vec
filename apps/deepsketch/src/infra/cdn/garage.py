from contextlib import closing
from dataclasses import dataclass

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.interfaces.ports import (
    ImageNotFoundError,
    ImageReader,
    ImageStoreUnavailableError,
)


@dataclass(frozen=True)
class GarageConfig:
    endpoint: str
    bucket: str
    region: str
    access_key: str
    secret_key: str
    timeout_seconds: float = 15.0


class GarageImageReader(ImageReader):
    def __init__(self, config: GarageConfig) -> None:
        self._config = config

    def read(self, board_id: str, extension: str = ".png") -> bytes:
        ext = extension if extension.startswith(".") else f".{extension}"
        keys = [f"rectified/{board_id}", f"boards/{board_id}{ext}"]
        if ext != ".png":
            keys.append(f"boards/{board_id}.png")

        client_config = Config(
            signature_version="s3v4",
            connect_timeout=self._config.timeout_seconds,
            read_timeout=self._config.timeout_seconds,
            retries={"total_max_attempts": 1},
            s3={"addressing_style": "path"},
            response_checksum_validation="when_required",
        )
        session = boto3.session.Session()
        with closing(
            session.client(
                "s3",
                endpoint_url=self._config.endpoint,
                region_name=self._config.region,
                aws_access_key_id=self._config.access_key,
                aws_secret_access_key=self._config.secret_key,
                config=client_config,
            )
        ) as client:
            last_not_found: Exception | None = None
            for key in keys:
                try:
                    response = client.get_object(
                        Bucket=self._config.bucket,
                        Key=key,
                    )
                    with closing(response["Body"]) as body:
                        return bytes(body.read())
                except ClientError as error:
                    code = error.response.get("Error", {}).get("Code", "")
                    if code in ("NoSuchKey", "NotFound", "404"):
                        last_not_found = error
                        continue
                    raise ImageStoreUnavailableError(
                        f"CDN storage error: {code}"
                    ) from error
                except (BotoCoreError, OSError) as error:
                    raise ImageStoreUnavailableError(
                        "Failed to download image from CDN"
                    ) from error

            raise ImageNotFoundError(
                f"Image not found in CDN for board_id={board_id}"
            ) from last_not_found
