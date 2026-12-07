"""Tests for the browser layer — ElementHit geometry without a real browser."""
import pytest
from omnipilot.tools.browser import ElementHit


def test_center_of_box():
    hit = ElementHit(selector="#btn", found=True,
                     box={"x": 10, "y": 20, "width": 100, "height": 50})
    assert hit.center == (60, 45)


def test_missing_box_has_no_center():
    hit = ElementHit(selector="#gone", found=True)
    assert hit.center is None
    notfound = ElementHit(selector="#nope", found=False)
    assert notfound.center is None


def test_found_flag_roundtrip():
    assert ElementHit(selector="a", found=True).found
    assert not ElementHit(selector="a", found=False).found


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
