"""App discovery & launching — fake Start Menu, no real process started."""
from pathlib import Path

import pytest

from omnipilot.tools import apps


@pytest.fixture()
def menu(tmp_path, monkeypatch):
    programs = tmp_path / "Programs"
    (programs / "Google Chrome.lnk").parent.mkdir(parents=True)
    (programs / "Google Chrome.lnk").write_text("", encoding="utf-8")
    (programs / "Notepad.lnk").write_text("", encoding="utf-8")
    (programs / "Spotify").mkdir()
    (programs / "Spotify" / "Spotify.lnk").write_text("", encoding="utf-8")
    (programs / "Uninstall Tool.lnk").write_text("", encoding="utf-8")
    (programs / "Readme.lnk").write_text("", encoding="utf-8")
    monkeypatch.setattr(apps, "start_menu_dirs", lambda: [programs])
    apps._INDEX.clear()
    yield programs
    apps._INDEX.clear()


def test_index_skips_uninstallers_and_readmes(menu):
    names = {e.name for e in apps.installed_apps(refresh=True)}
    assert "Notepad" in names and "Spotify" in names
    assert not any("Uninstall" in n or "Readme" in n for n in names)


def test_find_app_ranks_exact_name(menu):
    hits = apps.find_app("notepad")
    # Either the Start Menu shortcut or the system notepad.exe is correct.
    assert hits and hits[0].name.lower() == "notepad"


def test_find_app_fuzzy(menu):
    hits = apps.find_app("spotfy")
    assert hits and hits[0].name == "Spotify"


def test_find_app_uses_system_alias(menu):
    hits = apps.find_app("settings")
    assert hits and hits[0].path.startswith("ms-settings")


def test_launch_starts_the_matched_app(menu, monkeypatch):
    started = []
    monkeypatch.setattr(apps, "_start", lambda p: started.append(p))
    result = apps.launch("notepad")
    assert result.ok and "notepad" in result.detail.lower()
    assert started and started[0].lower().endswith((".lnk", ".exe"))


def test_launch_dry_run_does_not_start(menu, monkeypatch):
    started = []
    monkeypatch.setattr(apps, "_start", lambda p: started.append(p))
    result = apps.launch("spotify", dry_run=True)
    assert result.ok and started == []


def test_launch_unknown_app_fails_cleanly(menu, monkeypatch):
    monkeypatch.setattr(apps, "_start", lambda p: None)
    result = apps.launch("banana studio 3000")
    assert not result.ok
    assert "could not find" in result.detail


def test_open_path_missing(menu):
    result = apps.open_path("definitely-not-here-12345")
    assert not result.ok and "not found" in result.detail


def test_open_url_adds_scheme(menu, monkeypatch):
    opened = []
    monkeypatch.setattr(apps.webbrowser, "open", lambda u: opened.append(u))
    result = apps.open_url("example.com")
    assert result.ok and opened == ["https://example.com"]
