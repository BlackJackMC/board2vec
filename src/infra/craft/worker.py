import contextlib
import json
import sys


def main():
    request = json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):
        from runtime import infer

        result = infer(request)
    response = json.dumps(result, allow_nan=False)
    print(response)


if __name__ == "__main__":
    main()
