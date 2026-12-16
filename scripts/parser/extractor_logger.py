import logging
import os

import paths

LOG_FILENAME = "extractor.log"

logger = logging.getLogger("extractor_logger")

_configured = False


def configure():
    """Attach the file handler under whatever output root is set.

    Deferred instead of done at import because every module imports this one at
    import time, long before `--output` has been parsed; `main` calls this as
    soon as it knows the root. Nothing is logged before that, and calling it
    twice is a no-op.
    """
    global _configured
    if _configured:
        return

    os.makedirs(paths.root(), exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(paths.root(), LOG_FILENAME),
        level=logging.DEBUG,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%d-%m-%Y %H:%M:%S"
    )
    _configured = True
