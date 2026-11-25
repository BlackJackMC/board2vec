import argparse
import logging
import signal
import threading

from app.interfaces.classify_regions import ClassifyRegions
from app.use_cases.classify_regions import ClassifyRegionsUseCase
from app.use_cases.resolve_board import ResolveBoard
from infra.cdn.config import CdnConfig
from infra.cdn.image_reader import GarageImageReader
from infra.grpc.config import ServerConfig
from infra.grpc.server import SigLIP2Server
from infra.scored_classifier import ScoredClassifierAdapter

LOGGER = logging.getLogger(__name__)


def create_use_case() -> ClassifyRegions:
    from infra.SigLIP2 import SigLIP2

    return ClassifyRegionsUseCase(ScoredClassifierAdapter(SigLIP2()))


def main() -> int:
    argparse.ArgumentParser(description="Run the SigLIP2 unary gRPC server.").parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    shutdown = threading.Event()
    previous_handlers = {
        signum: signal.signal(signum, lambda *_: shutdown.set())
        for signum in (signal.SIGINT, signal.SIGTERM)
    }
    server = None
    try:
        config = ServerConfig.from_env()
        cdn_config = CdnConfig.from_env()
        image_reader = GarageImageReader(cdn_config) if cdn_config is not None else None
        board_resolver = ResolveBoard(image_reader)
        LOGGER.info("Loading SigLIP2 model")
        use_case = create_use_case()
        if shutdown.is_set():
            return 0
        server = SigLIP2Server(use_case, config, board_resolver=board_resolver)
        server.start()
        LOGGER.info("SigLIP2 ready at %s (bound port %d)", config.address, server.port)
        shutdown.wait()
        return 0
    except Exception:
        LOGGER.exception("SigLIP2 server failed")
        return 1
    finally:
        if server is not None:
            server.stop()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
