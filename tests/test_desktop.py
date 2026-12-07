"""Tests for the desktop controller (dry-run only — no real input)."""
import pytest
from omnipilot.tools.desktop import DesktopController, ActionLogEntry


def test_dry_run_logs_without_moving():
    c = DesktopController(dry_run=True)
    assert c.click(100, 200)
    assert c.type_text("hello")
    assert c.hotkey("ctrl", "v")
    assert c.scroll(-3)
    assert c.cursor == (-1, -1)  # dry-run never reads the real cursor
    assert [e.action for e in c.log] == ["click", "type", "hotkey", "scroll"]
    assert all(e.ok for e in c.log)
    assert "(dry-run)" in c.log[0].detail


def test_summary_renders():
    c = DesktopController(dry_run=True)
    c.click(1, 2)
    out = c.summary()
    assert "click" in out and "ok" in out


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
