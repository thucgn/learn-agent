import logging


def setup_logging():
    root = logging.getLogger()
    if root.handlers:
        raise Exception("logging has beed setted!")

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s [%(name)s] %(filename)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


setup_logging()

