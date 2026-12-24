# Browser tests (run by hand)

These tests open drawings of `topo.draw` in Chromium and in a real
JupyterLab. They are **skipped automatically** where Playwright, a
Chromium or JupyterLab is missing, which includes the CI runners. Run them
after a change to `pytopo3d/drawing/`.

`test_page.py` turns a saved page, plays the replay, puts twenty drawings
on one page, opens it on dark paper and without scripts, and compares the
viewer with the PNG of the same drawing. `test_jupyterlab.py` runs a
notebook, turns and replays its drawing, saves it, opens it again, opens
it as an untrusted notebook and tries the dark theme.

```bash
python -m venv .venv-browser && source .venv-browser/bin/activate
pip install -e . pytest playwright jupyterlab
playwright install chromium
python -m pytest tests/browser -v
```

Set `CHROMIUM` to the path of a browser to use one that is already
installed. Rendering runs on the CPU, so no graphics card is needed. Try
Safari, Firefox and hosted notebooks by hand before a release.
