"""Start the web app: python -m web"""
import argparse

from . import create_app


def main() -> None:
    parser = argparse.ArgumentParser(prog="web", description="Run the BookScan web app.")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="use 0.0.0.0 to let phones on the same network open it",
    )
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    create_app().run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
