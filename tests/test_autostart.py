"""Login autostart — install/uninstall against a temporary Startup folder."""
from pathlib import Path

import pytest

from omnipilot import autostart


@pytest.fixture()
def startup(tmp_path, monkeypatch):
    monkeypatch.setattr(autostart, "startup_dir", lambda: tmp_path)
    return tmp_path


def test_install_creates_launcher(startup):
    path = autostart.install()
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "omnipilot daemon" in text
    assert str(autostart.PROJECT_ROOT) in text


def test_status_reflects_install_and_uninstall(startup):
    assert autostart.status()["installed"] is False
    autostart.install()
    st = autostart.status()
    assert st["installed"] is True
    assert st["path"].endswith(autostart.launcher_path().suffix)
    assert "omnipilot daemon" in st["command"]
    assert autostart.uninstall() is True
    assert autostart.status()["installed"] is False
    assert autostart.uninstall() is False


def test_install_with_voice_writes_the_flag(startup):
    path = autostart.install(voice=True)
    assert "--voice" in path.read_text(encoding="utf-8")
    assert autostart.status()["voice"] is True
    autostart.uninstall()
    assert autostart.status()["voice"] is False


def test_install_with_voice_live_writes_both_flags(startup):
    path = autostart.install(voice=True, voice_live=True)
    text = path.read_text(encoding="utf-8")
    assert "--voice" in text
    assert "--voice-live" in text
    st = autostart.status()
    assert st["voice"] is True
    assert st["voice_live"] is True
    assert "--voice-live" in st["command"]
    autostart.uninstall()


def test_voice_live_implies_voice(startup):
    path = autostart.install(voice_live=True)
    text = path.read_text(encoding="utf-8")
    assert "--voice " in text and "--voice-live" in text
    autostart.uninstall()


def test_launcher_python_is_venv_pythonw_when_present(startup):
    exe = autostart.python_executable()
    assert exe.exists()
    if autostart._is_windows():
        assert exe.name.lower() == "pythonw.exe"
