from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class ServiceConfig:
    host: str = "0.0.0.0"
    port: int = 50054
    device: str = "cuda:0"
    udf_weights: Path = Path("data/models/deepsketch/udf_full.pth")
    ndc_weights: Path = Path("data/models/deepsketch/ndc_full.pth")
    garage_endpoint: str | None = None
    garage_bucket: str = "board2vec"
    garage_region: str = "garage"
    garage_access_key: str = ""
    garage_secret_key: str = ""


def load_config(environ: dict[str, str] | None = None) -> ServiceConfig:
    env = os.environ if environ is None else environ
    raw_port = env.get("DEEPSKETCH_PORT", "").strip()
    port = int(raw_port) if raw_port else 50054
    garage_endpoint = env.get("GARAGE_ENDPOINT", "").strip() or None

    config = ServiceConfig(
        host=env.get("DEEPSKETCH_HOST", "0.0.0.0").strip(),
        port=port,
        device=env.get("DEEPSKETCH_DEVICE", "cuda:0").strip(),
        udf_weights=Path(
            env.get("DEEPSKETCH_UDF_WEIGHTS", "data/models/deepsketch/udf_full.pth")
        ),
        ndc_weights=Path(
            env.get("DEEPSKETCH_NDC_WEIGHTS", "data/models/deepsketch/ndc_full.pth")
        ),
        garage_endpoint=garage_endpoint,
        garage_bucket=env.get("GARAGE_BUCKET", "board2vec").strip(),
        garage_region=env.get("GARAGE_REGION", "garage").strip(),
        garage_access_key=env.get("GARAGE_ACCESS_KEY", "").strip(),
        garage_secret_key=env.get("GARAGE_SECRET_KEY", "").strip(),
    )

    if not config.host or not config.device:
        raise ValueError("DEEPSKETCH_HOST and DEEPSKETCH_DEVICE must not be empty")
    if not 1 <= config.port <= 65535:
        raise ValueError("DEEPSKETCH_PORT must be between 1 and 65535")

    return config
