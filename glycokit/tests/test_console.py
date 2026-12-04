"""Tests of glycokit.console (the autouse fixture resets the mode to 'never')."""
import io
from pathlib import Path

import pytest

from glycokit import console
from glycokit.console import (
    diagnostic, error, heading, info, set_color_mode, style, use_color, warning,
    written,
)


class _Stream(io.StringIO):

    def __init__(self, tty):
        super().__init__()
        self._tty = tty

    def isatty(self):
        return self._tty


def test_set_color_mode_rejects_unknown():
    with pytest.raises(ValueError, match="auto, always or never"):
        set_color_mode("sometimes")


@pytest.mark.parametrize(
    "cmode, expected", [("always", True), ("never", False)])
def test_explicit_mode_beats_environment_and_tty(monkeypatch, cmode, expected):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("FORCE_COLOR", "1")
    set_color_mode(cmode)
    assert use_color(_Stream(tty=not expected)) is expected


@pytest.mark.parametrize(
    "env, tty, expected", [
        ({}, True, True), ({}, False, False), ({
            "NO_COLOR": "1"
        }, True, False), ({
            "NO_COLOR": "1",
            "FORCE_COLOR": "1"
        }, True, False),  # NO_COLOR wins
        ({
            "FORCE_COLOR": "1"
        }, False, True), ({
            "CLICOLOR_FORCE": "1"
        }, False, True), ({
            "GLYCO_STREAMLIT": "1"
        }, True, False),
        ({
            "GLYCO_STREAMLIT": "1",
            "FORCE_COLOR": "1"
        }, False, True), ({
            "NO_COLOR": ""
        }, True, True),  # empty is ignored
    ])
def test_auto_mode(monkeypatch, env, tty, expected):
    set_color_mode("auto")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert use_color(_Stream(tty)) is expected


def test_is_tty_handles_odd_streams():
    closed = io.StringIO()
    closed.close()
    assert console._is_tty(closed) is False
    assert console._is_tty(object()) is False


def test_style():
    set_color_mode("always")
    assert style("x", "bold", "red") == "\x1b[1;31mx\x1b[0m"
    assert style(5, "dim") == "\x1b[2m5\x1b[0m"
    assert style("x") == "x"
    with pytest.raises(KeyError):
        style("x", "purple")
    set_color_mode("never")
    assert style("x", "bold") == "x"
    assert style("x", "purple") == "x"  # unknown names are not checked when off


@pytest.mark.parametrize(
    "func, tag, stream", [
        (info, "info", "out"), (warning, "warning", "err"),
        (error, "error", "err"),
    ])
def test_tagged_lines(capsys, func, tag, stream):
    func("hello")
    captured = capsys.readouterr()
    assert getattr(captured, stream) == f"[{tag}] hello\n"


def test_info_colored(capsys):
    set_color_mode("always")
    info("msg")
    assert capsys.readouterr().out == "\x1b[1;34m[info]\x1b[0m msg\n"


def test_heading_and_diagnostic(capsys):
    buf = io.StringIO()
    heading("Title", stream=buf)
    assert buf.getvalue() == "Title\n"
    diagnostic("a", 1, None)
    assert capsys.readouterr().out == "a 1 None\n"


def test_written_relative_path_and_rows(tmp_path, capsys):
    written("Residue summary", tmp_path / "sub" / "r.csv", 1234, base=tmp_path)
    rel = Path("sub", "r.csv")
    assert capsys.readouterr().out == (
        f"  ok  {'Residue summary':<26} {rel}  (1,234 rows)\n")


def test_written_outside_base_keeps_path(tmp_path, capsys):
    other = tmp_path / "x.csv"
    written("X", other, base=tmp_path / "elsewhere")
    assert capsys.readouterr().out == f"  ok  {'X':<26} {other}\n"
