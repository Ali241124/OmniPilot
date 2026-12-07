"""Offline tests for the Vision Agent's response parsing (no Ollama call)."""
from pathlib import Path
import pytest

from omnipilot.agents.vision import VisionAgent, LocatedElement, ScreenObservation


class FakeLLM:
    """Returns canned responses; records the prompts it was asked."""
    def __init__(self, canned: str):
        self.canned = canned
        self.calls: list[str] = []

    def chat_with_image(self, image_path, prompt, model=None):
        self.calls.append(prompt)
        return self.canned


def test_describe_splits_narrative_and_list():
    canned = (
        "Chrome is open showing the LinkedIn jobs page. The search box "
        "contains 'AI intern'. Below are listings.\n"
        "- Search box\n- Apply button\n- Results list"
    )
    va = VisionAgent(FakeLLM(canned))
    obs = va.describe("shot.png")
    assert obs.description.startswith("Chrome is open")
    assert obs.elements == ["Search box", "Apply button", "Results list"]
    assert isinstance(obs, ScreenObservation)


def test_describe_no_list():
    va = VisionAgent(FakeLLM("A blank desktop with a taskbar at the bottom."))
    obs = va.describe("s.png")
    assert obs.description and not obs.elements


def test_locate_parsed_lines():
    canned = "FOUND: yes\nREGION: top\nDETAILS: the X close button at top-right"
    va = VisionAgent(FakeLLM(canned))
    loc = va.locate("s.png", "close button")
    assert loc.found is True
    assert loc.region == "top"
    assert loc.details.startswith("the X close")


def test_locate_not_found():
    va = VisionAgent(FakeLLM("FOUND: no\nREGION: unknown\nDETAILS: no such element visible"))
    loc = va.locate("s.png", "nonexistent widget")
    assert loc.found is False and loc.region == "unknown"


def test_locate_messy_case_and_spacing():
    va = VisionAgent(FakeLLM("found: YES\nregion: left\ndetails: sidebar menu"))
    loc = va.locate("s.png", "sidebar")
    assert loc.found and loc.region == "left"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
