import logging

from luxprediction.pipeline import run


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run()
