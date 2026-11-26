import math
import os
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 50052
    max_message_bytes: int = 16777216
    rpc_workers: int = 4
    max_concurrent_inferences: int = 1
    shutdown_grace_seconds: float = 30.0

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ValueError("Server host must not be empty.")
        if not 0 <= self.port <= 65535:
            raise ValueError("Server port must be between 0 and 65535.")
        if not 0 < self.max_message_bytes <= 2147483647:
            raise ValueError("Message limit must fit a positive signed 32-bit integer.")
        if self.rpc_workers < 1:
            raise ValueError("RPC worker count must be positive.")
        if not 1 <= self.max_concurrent_inferences <= self.rpc_workers:
            raise ValueError("Inference concurrency must be between 1 and the RPC worker count.")
        if not math.isfinite(self.shutdown_grace_seconds) or self.shutdown_grace_seconds < 0:
            raise ValueError("Shutdown grace must be finite and nonnegative.")

    @property
    def address(self) -> str:
        host = f"[{self.host}]" if ":" in self.host and not self.host.startswith("[") else self.host
        return f"{host}:{self.port}"

    @classmethod
    def from_env(cls, environment: Mapping[str, str] | None = None) -> "ServerConfig":
        env = os.environ if environment is None else environment
        return cls(
            host=env.get("SIGLIP2_HOST", "127.0.0.1"),
            port=int(env.get("SIGLIP2_PORT", "50052")),
            max_message_bytes=int(env.get("SIGLIP2_MAX_MESSAGE_BYTES", "16777216")),
            rpc_workers=int(env.get("SIGLIP2_RPC_WORKERS", "4")),
            max_concurrent_inferences=int(env.get("SIGLIP2_MAX_CONCURRENT_INFERENCES", "1")),
            shutdown_grace_seconds=float(env.get("SIGLIP2_SHUTDOWN_GRACE_SECONDS", "30")),
        )
