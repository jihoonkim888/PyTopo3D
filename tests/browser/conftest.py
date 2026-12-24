"""One Chromium for the browser tests, with software rendering so that no GPU is needed."""

import os

import pytest

playwright = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="session")
def browser():
    options = dict(args=["--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
    if os.environ.get("CHROMIUM"):
        options["executable_path"] = os.environ["CHROMIUM"]
    with playwright.sync_playwright() as p:
        try:
            chromium = p.chromium.launch(**options)
        except playwright.Error as error:
            pytest.skip(f"No Chromium for Playwright: {str(error).splitlines()[0]}")
        yield chromium
        chromium.close()


@pytest.fixture
def open_page(browser):
    """Open a file or an address and collect errors and requests."""
    contexts = []

    def go(address, **options):
        context = browser.new_context(viewport=dict(width=900, height=900), **options)
        contexts.append(context)
        page = context.new_page()
        page.errors, page.asked = [], []
        page.on("pageerror", lambda e: page.errors.append(str(e)))
        page.on("console", lambda m: page.errors.append(m.text) if m.type == "error" else None)
        page.on("request", lambda r: page.asked.append(r.url))
        page.goto(address)
        return page

    yield go
    for context in contexts:
        context.close()
