from botocore.exceptions import ClientError

from ...app.interfaces.image_store import ImageStoreGateway


class GarageImageStore(ImageStoreGateway):
    def __init__(self, s3_client, bucket: str) -> None:
        self._client = s3_client
        self._bucket = bucket

    def read(self, image_id: str) -> bytes:
        key = f"rectified/{image_id}"

        try:
            response = self._client.get_object(
                Bucket=self._bucket,
                Key=key,
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "NoSuchKey":
                raise FileNotFoundError(f"Image not found: {image_id}") from exc
            raise

        body = response["Body"]
        try:
            return body.read()
        finally:
            body.close()