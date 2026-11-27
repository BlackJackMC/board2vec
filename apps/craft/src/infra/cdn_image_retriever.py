import os
from pathlib import PurePosixPath

import boto3
from botocore.exceptions import ClientError

from app.interfaces.image_retriever import ImageRetrieverGateway
from packages.domain.entities import Board


class CdnImageRetriever(ImageRetrieverGateway):
    def __init__(self) -> None:
        self._s3_client = boto3.client(
            "s3",
            endpoint_url=os.environ["CDN_ENDPOINT"],
            region_name=os.environ.get("CDN_REGION", "garage"),
            aws_access_key_id=os.environ["CDN_ACCESS_KEY"],
            aws_secret_access_key=os.environ["CDN_SECRET_KEY"],
        )
        self._bucket = os.environ["CDN_BUCKET"]
        self._key_prefix = os.environ.get("CRAFT_IMAGE_KEY_PREFIX", "").strip().strip("/")

    def retrieve(self, image_id: str) -> Board:
        if not image_id or not image_id.strip():
            raise ValueError("image_id must not be empty.")

        object_key = f"{self._key_prefix}/{image_id}" if self._key_prefix else image_id
        try:
            response = self._s3_client.get_object(
                Bucket=self._bucket,
                Key=object_key,
            )
        except ClientError as error:
            error_code = error.response.get("Error", {}).get("Code")
            status_code = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")

            if error_code in {"NoSuchKey", "NotFound", "404"} or status_code == 404:
                raise FileNotFoundError(f"Image '{image_id}' was not found.") from error

            raise

        body = response["Body"]

        try:
            image_data = body.read()
        finally:
            body.close()

        if not image_data:
            raise ValueError("Retrieved image data must not be empty.")

        extension = PurePosixPath(object_key).suffix.lower()

        return Board(
            id=image_id,
            data=image_data,
            extension=extension,
        )
