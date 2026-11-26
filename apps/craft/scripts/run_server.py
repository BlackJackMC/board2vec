import os
import sys
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_DIR.parents[1]


def main() -> None:
    environment = os.environ.copy()
    paths = [
        str(SERVICE_DIR / "src"),
        str(SERVICE_DIR / "generated"),
        str(REPO_ROOT),
    ]
    environment["PYTHONPATH"] = os.pathsep.join(paths)

    os.execve(
        sys.executable,
        [sys.executable, str(SERVICE_DIR / "src" / "main.py")] + sys.argv[1:],
        environment,
    )


if __name__ == "__main__":
    main()
