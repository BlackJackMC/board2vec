import os

import boto3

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

    def retrieve(self, image_id: str) -> Board:
        response = self._s3_client.get_object(
            Bucket=self._bucket,
            Key=image_id,
        )
        image_data = response["Body"].read()
        extension = image_id.split(".")[-1] if "." in image_id else ""

        return Board(
            id=image_id,
            data=image_data,
            extension=extension,
        )
