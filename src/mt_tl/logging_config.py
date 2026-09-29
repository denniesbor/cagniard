"""
Role: Logger factory for the magnetotelluric package.
Description: Provides a single configured logger factory so library modules
never call print. Handlers attach once per process. The level is read from the
MT_TL_LOG_LEVEL environment variable and falls back to INFO.
Author: Dennies Bor
"""

import logging
import os

_CONFIGURED = False


def _configure() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    level = os.environ.get("MT_TL_LOG_LEVEL", "INFO").upper()
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s %(message)s",
                          datefmt="%H:%M:%S")
    )
    root = logging.getLogger("mt_tl")
    root.setLevel(level)
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    _configure()
    if not name.startswith("mt_tl"):
        name = "mt_tl." + name.rsplit(".", 1)[-1]
    return logging.getLogger(name)
