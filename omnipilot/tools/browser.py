"""Browser automation layer (Phase 4).

Wraps Playwright's sync API. Grounding is DOM-based (not vision):
elements are found via role/selector and their bounding boxes returned
in real viewport coordinates. This is far more reliable than asking a
small vision model where a button is.

A single long-lived `BrowserController` owns the browser+page; the
autonomous loop (Phase 5) drives it step by step.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from playwright.sync_api import sync_playwright, Browser, Page


@dataclass
class ElementHit:
    """A located DOM element and where it is on screen."""
    selector: str
    found: bool
    box: Optional[dict] = None     # {"x","y","width","height"} in viewport px
    text: Optional[str] = None

    @property
    def center(self) -> Optional[tuple[int, int]]:
        if not self.box:
            return None
        b = self.box
        return int(b["x"] + b["width"] / 2), int(b["y"] + b["height"] / 2)


class BrowserController:
    def __init__(self, headless: bool = True, user_agent: str = ""):
        self._pw = sync_playwright().start()
        launch_args = []
        self._browser: Browser = self._pw.chromium.launch(
            headless=headless, args=launch_args
        )
        ctx_kwargs = {"user_agent": user_agent} if user_agent else {}
        self._context = self._browser.new_context(**ctx_kwargs)
        self.page: Page = self._context.new_page()
        self._page_closed = False

    # ---- lifecycle ------------------------------------------------------
    def close(self):
        try:
            self._context.close()
            self._browser.close()
        finally:
            self._pw.stop()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- navigation -----------------------------------------------------
    def goto(self, url: str, wait: str = "domcontentloaded") -> str:
        self.page.goto(url, wait_until=wait, timeout=45_000)
        return self.page.title()

    @property
    def url(self) -> str:
        return self.page.url

    @property
    def title(self) -> str:
        return self.page.title()

    def screenshot(self, path: Optional[Path] = None) -> Path:
        p = Path(path) if path else Path("screenshots") / "browser.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(p), full_page=False)
        return p

    # ---- DOM grounding --------------------------------------------------
    def find(self, selector: str) -> ElementHit:
        """Locate the first element matching a CSS selector.

        Uses an invisible query so off-viewport elements still report a
        position relative to the page (we scroll them into view first).
        """
        try:
            self.page.wait_for_selector(selector, timeout=8_000, state="attached")
            loc = self.page.locator(selector).first
            loc.scroll_into_view_if_needed()
            box = loc.bounding_box()
            text = loc.inner_text(timeout=1_500) if box else None
            if box:
                return ElementHit(selector=selector, found=True, box=box, text=text)
            return ElementHit(selector=selector, found=True)
        except Exception:
            return ElementHit(selector=selector, found=False)

    def find_by_role(self, role: str, name: Optional[str] = None,
                      **kw) -> ElementHit:
        """Locate via accessibility role + name (most human-like).

        e.g. find_by_role("button", name="Apply")
        """
        role_sel = f"role={role}"
        try:
            if name:
                self.page.get_by_role(role, name=name).first.scroll_into_view_if_needed(timeout=8_000)
                box = self.page.get_by_role(role, name=name).first.bounding_box()
                return ElementHit(selector=f"{role_sel}[name={name!r}]",
                                   found=True, box=box)
            self.page.get_by_role(role).first.scroll_into_view_if_needed(timeout=8_000)
            box = self.page.get_by_role(role).first.bounding_box()
            return ElementHit(selector=f"{role_sel}", found=True, box=box)
        except Exception:
            return ElementHit(selector=f"{role_sel}", found=False)

    # ---- actions --------------------------------------------------------
    def click(self, selector: str) -> bool:
        try:
            self.page.click(selector, timeout=10_000)
            return True
        except Exception:
            return False

    def click_element(self, hit: ElementHit) -> bool:
        """Click a located DOM element by re-locating it (safer than raw x/y
        since the page may have reflowed). Falls back to a viewport click."""
        if not hit.found:
            return False
        try:
            self.page.click(hit.selector, timeout=10_000)
            return True
        except Exception:
            c = hit.center
            if c:
                self.page.mouse.click(c[0], c[1])
                return True
            return False

    def type(self, selector: str, text: str) -> bool:
        try:
            self.page.fill(selector, text, timeout=10_000)
            return True
        except Exception:
            return False

    def text_of(self, selector: str) -> str:
        try:
            return self.page.inner_text(selector, timeout=5_000)
        except Exception:
            return ""

    def page_text_snippet(self, max_chars: int = 4_000) -> str:
        """Readable text of the page body — for 'extract info' steps."""
        try:
            body = self.page.inner_text("body", timeout=8_000)
            return body[:max_chars]
        except Exception:
            return ""
