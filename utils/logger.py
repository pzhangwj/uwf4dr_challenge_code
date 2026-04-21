import logging
import os


def create_logger(save_path, name=""):
    os.makedirs(save_path, exist_ok=True)
    filename = os.path.join(save_path, f"log_{name}.txt")
    logger_name = f"uwf4dr_{name or 'default'}"

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fh = logging.FileHandler(filename, mode="a+")
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logger.addHandler(console)

    return logger
