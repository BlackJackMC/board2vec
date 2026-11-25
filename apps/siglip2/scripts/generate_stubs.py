import argparse
import subprocess
import sys
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parents[1]
CONTRACT_DIR = SERVICE_DIR.parents[1] / "packages/contracts"


def generate(output: Path) -> None:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "grpc_tools.protoc",
            f"--proto_path={CONTRACT_DIR}",
            f"--python_out={output}",
            f"--pyi_out={output}",
            str(CONTRACT_DIR / "common.proto"),
            str(CONTRACT_DIR / "siglip2.proto"),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "grpc_tools.protoc",
            f"--proto_path={CONTRACT_DIR}",
            f"--grpc_python_out={output}",
            str(CONTRACT_DIR / "siglip2.proto"),
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SigLIP2 Python and gRPC stubs.")
    parser.add_argument("--output", type=Path, default=SERVICE_DIR / "generated")
    generate(parser.parse_args().output)
