"""Shared test setup."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QMessageBox


@pytest.fixture(autouse=True)
def _auto_answer_yes_to_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Modal questions (e.g. 'quit with unexported rows?') would block headless tests; tests that care patch their own answer."""
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
