"""Start the isolated SigLIP2 server regardless of the caller's working directory."""

import os
import sys
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_DIR.parents[1]


def main() -> None:
    environment = os.environ.copy()
    # Keep deployment settings, but isolate imports from other services' app/infra packages.
    paths = [str(SERVICE_DIR / "src"), str(SERVICE_DIR / "generated"), str(REPO_ROOT)]
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    # Replace this process so SIGTERM/SIGINT reach the server's shutdown handlers.
    os.execve(
        sys.executable,
        [sys.executable, str(SERVICE_DIR / "src/main.py"), *sys.argv[1:]],
        environment,
    )


if __name__ == "__main__":
    main()
