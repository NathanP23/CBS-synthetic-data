"""Configure explicit, project-local logging without exposing exception details."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import TracebackType


class SanitizedFormatter(logging.Formatter):
    """Format log records without exception or stack contents that may contain data."""

    def formatException(
        self,
        ei: tuple[type[BaseException], BaseException, TracebackType | None]
        | tuple[None, None, None],
    ) -> str:
        """Replace exception details in ei with a fixed message; return that message."""
        return "Exception details omitted"

    def formatStack(self, stack_info: str) -> str:
        """Replace stack_info with a fixed message and return it without local data."""
        return "Stack details omitted"


def configure_logging(log_directory: Path, level: int = logging.INFO) -> logging.Logger:
    """Configure console and rotating project-local file logging and return the logger.

    Call explicitly at startup. log_directory must resolve inside the project; level
    must be DEBUG, INFO, WARNING, or ERROR. Existing package handlers are closed
    and replaced on success. Callers must use sanitized messages without data values.
    Raises ValueError for an invalid directory or level and OSError for file failures.
    """
    if level not in (logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR):
        raise ValueError("Logging level must be DEBUG, INFO, WARNING, or ERROR")
    project_root = Path(__file__).resolve().parent.parent
    directory = log_directory.resolve()
    if not directory.is_relative_to(project_root):
        raise ValueError("Log directory must be inside the project")
    directory.mkdir(parents=True, exist_ok=True)
    log_file = directory / "cbs_synth.log"
    if not log_file.resolve().is_relative_to(project_root):
        raise ValueError("Log file must resolve inside the project")
    formatter = SanitizedFormatter(
        "[%(asctime)s] %(filename)s::%(funcName)s %(message)s",
        datefmt="%Y-%m-%d, %H:%M:%S",
    )
    file_handler = RotatingFileHandler(
        log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    console_handler = logging.StreamHandler()
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    logger = logging.getLogger("cbs_synth")
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(level)
    logger.propagate = False
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger
