"""Exercise explicit logging setup and its privacy and failure boundaries."""

import logging
import re
import subprocess
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pytest
from cbs_synth.logging_setup import SanitizedFormatter, configure_logging


def test_logging_to_both_sinks_and_reinitialization(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify one formatted message per sink after repeated setup in tmp_path."""
    logger = configure_logging(tmp_path)
    logger = configure_logging(tmp_path)
    logger.info("Ready")
    console = capsys.readouterr().err
    content = (tmp_path / "cbs_synth.log").read_text(encoding="utf-8")
    pattern = r"^\[\d{4}-\d{2}-\d{2}, \d{2}:\d{2}:\d{2}\] test_logging_setup.py::test_logging_to_both_sinks_and_reinitialization Ready\n$"
    assert re.fullmatch(pattern, console)
    assert content == console
    assert len(logger.handlers) == 2


def test_level_and_sanitized_exception(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check level filtering and that exception details do not reach either sink."""
    logger = configure_logging(tmp_path, logging.WARNING)
    logger.info("Hidden at this level")
    try:
        raise ValueError("sensitive-example-value")
    except ValueError:
        logger.exception("Validation failed")
    console = capsys.readouterr().err
    content = (tmp_path / "cbs_synth.log").read_text(encoding="utf-8")
    for output in (console, content):
        assert "Validation failed" in output
        assert "Exception details omitted" in output
        assert "sensitive-example-value" not in output
        assert "Hidden at this level" not in output


def test_formatter_hides_stack() -> None:
    """Verify stack formatting omits its supplied text and returns a fixed notice."""
    assert (
        SanitizedFormatter().formatStack("sensitive stack") == "Stack details omitted"
    )


@pytest.mark.parametrize(
    "level", [logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR]
)
def test_supported_levels(tmp_path: Path, level: int) -> None:
    """Verify each supported level is applied to the logger for tmp_path."""
    assert configure_logging(tmp_path, level).level == level


def test_invalid_level_does_not_create_directory(tmp_path: Path) -> None:
    """Reject an unsupported level before creating the requested log directory."""
    directory = tmp_path / "logs"
    with pytest.raises(ValueError, match="Logging level"):
        configure_logging(directory, logging.CRITICAL)
    assert not directory.exists()


def test_external_directory_rejected(tmp_path: Path) -> None:
    """Reject a resolved directory outside the project without writing to it."""
    with pytest.raises(ValueError, match="inside the project"):
        configure_logging(Path(tmp_path.anchor) / "outside-project")


def test_file_creation_failure_keeps_existing_handlers(tmp_path: Path) -> None:
    """Surface a file error without replacing an existing working logger setup."""
    logger = configure_logging(tmp_path / "good")
    handlers = logger.handlers[:]
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "cbs_synth.log").mkdir()
    with pytest.raises(OSError):
        configure_logging(bad)
    assert logger.handlers == handlers


def test_import_has_no_logging_side_effects(tmp_path: Path) -> None:
    """Import in a fresh process from tmp_path and check no log file is created."""
    subprocess.run(
        [sys.executable, "-B", "-c", "import cbs_synth.logging_setup"],
        cwd=tmp_path,
        check=True,
    )
    assert list(tmp_path.iterdir()) == []


def test_rotation_preserves_previous_messages(tmp_path: Path) -> None:
    """Force rotation in tmp_path and verify the prior file remains readable."""
    logger = configure_logging(tmp_path)
    logger.info("First message")
    handler = next(
        handler
        for handler in logger.handlers
        if isinstance(handler, RotatingFileHandler)
    )
    handler.maxBytes = 1
    logger.info("Second message")
    assert "First message" in (tmp_path / "cbs_synth.log.1").read_text(encoding="utf-8")
    assert "Second message" in (tmp_path / "cbs_synth.log").read_text(encoding="utf-8")


def test_symlink_escape_is_rejected(tmp_path: Path) -> None:
    """Reject a project-local symlink resolving outside the project before writing."""
    link = tmp_path / "external"
    link.symlink_to(Path(tmp_path.anchor), target_is_directory=True)
    with pytest.raises(ValueError, match="inside the project"):
        configure_logging(link / "outside-project")


def test_log_file_symlink_escape_is_rejected(tmp_path: Path) -> None:
    """Reject a log-file symlink to outside the project before opening it."""
    (tmp_path / "cbs_synth.log").symlink_to(
        Path(tmp_path.anchor) / "outside-project-log"
    )
    with pytest.raises(ValueError, match="inside the project"):
        configure_logging(tmp_path)
