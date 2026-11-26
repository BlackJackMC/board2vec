import logging
import os

import boto3
from botocore.config import Config

from .app.use_cases.vectorize_handwriting import VectorizeHandwritingUseCase
from .infra.model.inksight import TensorFlowInkSightModel
from .infra.storage.garage import GarageImageStore
from .presentation.grpc.server import create_server


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    s3_client = boto3.client(
        "s3",
        endpoint_url=os.environ["CDN_ENDPOINT"],
        region_name=os.environ["CDN_REGION"],
        aws_access_key_id=os.environ["CDN_ACCESS_KEY"],
        aws_secret_access_key=os.environ["CDN_SECRET_KEY"],
        config=Config(s3={"addressing_style": "path"}),
    )
    image_store = GarageImageStore(s3_client, os.environ["CDN_BUCKET"])

    model_path = os.getenv("INKSIGHT_MODEL_PATH", "Derendering/InkSight-Small-p")
    logger.info("Loading InkSight model")
    vectorizer = TensorFlowInkSightModel(model_path)

    use_case = VectorizeHandwritingUseCase(image_store, vectorizer)
    port = int(os.getenv("INKSIGHT_PORT", "50053"))
    server, bound_port = create_server(use_case, f"0.0.0.0:{port}")

    server.start()
    logger.info("InkSight gRPC listening on port %s", bound_port)
    server.wait_for_termination()


if __name__ == "__main__":
    main()