from uuid import uuid4

import pytest

from app.dtos.cdn import CdnDownloadResultDTO, CdnUploadResultDTO
from infra.cdn import GarageCdnStorage

pytestmark = pytest.mark.integration


def test_garage_cdn_upload_and_download_svg_integration(
    garage_cdn_config: dict[str, str],
) -> None:
    board_id = str(uuid4())
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M 0 0 L 10 10"/></svg>'

    with GarageCdnStorage(**garage_cdn_config) as storage:
        uploaded = storage.upload_object(
            f"results/{board_id}.svg",
            svg.encode("utf-8"),
            "image/svg+xml",
        )
        assert isinstance(uploaded, CdnUploadResultDTO)
        assert uploaded.bucket == garage_cdn_config["bucket"]
        assert uploaded.key == f"results/{board_id}.svg"

        downloaded = storage.download_object(uploaded.key)
        assert isinstance(downloaded, CdnDownloadResultDTO)
        assert downloaded.data.decode("utf-8") == svg
