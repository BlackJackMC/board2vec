from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

from apps.inksight.src.infra.storage.garage import GarageImageStore

IMAGE_ID = "7f985c76-1a1b-43a0-8d53-49ec067e9342"


def test_read_fetches_image_and_closes_body():
    client = Mock()
    body = Mock()
    body.read.return_value = b"image contents"
    client.get_object.return_value = {"Body": body}
    store = GarageImageStore(client, "board2vec")

    assert store.read(IMAGE_ID) == b"image contents"

    client.get_object.assert_called_once_with(
        Bucket="board2vec",
        Key=f"rectified/{IMAGE_ID}",
    )
    body.close.assert_called_once_with()


def test_read_raises_file_not_found_for_missing_key():
    client = Mock()
    client.get_object.side_effect = ClientError(
        {"Error": {"Code": "NoSuchKey", "Message": "Missing object"}},
        "GetObject",
    )
    store = GarageImageStore(client, "board2vec")

    with pytest.raises(FileNotFoundError):
        store.read(IMAGE_ID)