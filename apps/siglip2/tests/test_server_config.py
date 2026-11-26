import pytest
from infra.grpc.config import ServerConfig


def test_server_config_defaults_match_safe_initial_concurrency() -> None:
    config = ServerConfig.from_env({})
    assert config.address == "127.0.0.1:50052"
    assert config.max_concurrent_inferences == 1
    assert config.rpc_workers == 4
    assert config.max_message_bytes == 16777216


def test_server_config_reads_environment() -> None:
    config = ServerConfig.from_env({
        "SIGLIP2_HOST": "::1",
        "SIGLIP2_PORT": "0",
        "SIGLIP2_MAX_MESSAGE_BYTES": "1024",
        "SIGLIP2_RPC_WORKERS": "3",
        "SIGLIP2_MAX_CONCURRENT_INFERENCES": "2",
        "SIGLIP2_SHUTDOWN_GRACE_SECONDS": "0.5",
    })
    assert config.address == "[::1]:0"
    assert config.max_message_bytes == 1024
    assert config.max_concurrent_inferences == 2
    assert config.shutdown_grace_seconds == 0.5


@pytest.mark.parametrize("environment", [
    {"SIGLIP2_HOST": " "},
    {"SIGLIP2_PORT": "-1"},
    {"SIGLIP2_PORT": "65536"},
    {"SIGLIP2_PORT": "invalid"},
    {"SIGLIP2_MAX_MESSAGE_BYTES": "0"},
    {"SIGLIP2_MAX_MESSAGE_BYTES": "2147483648"},
    {"SIGLIP2_RPC_WORKERS": "0"},
    {"SIGLIP2_MAX_CONCURRENT_INFERENCES": "0"},
    {"SIGLIP2_MAX_CONCURRENT_INFERENCES": "5"},
    {"SIGLIP2_SHUTDOWN_GRACE_SECONDS": "-1"},
    {"SIGLIP2_SHUTDOWN_GRACE_SECONDS": "nan"},
    {"SIGLIP2_SHUTDOWN_GRACE_SECONDS": "inf"},
])
def test_invalid_config_fails_fast(environment: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        ServerConfig.from_env(environment)
