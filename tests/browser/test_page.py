"""Drawings in a page: turning, replay, many at once, dark paper, and the same picture as in a file."""

import base64
import io

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter

import pytopo3d as topo
from pytopo3d.drawing import page as pages
from tests.test_drawing import lesson
from tests.test_drawing_conditions import block, unusual, wall

READY = "document.querySelectorAll('.pt3d img').length == 0"


@pytest.fixture(scope="module")
def solved():
    settings = topo.OptimizationSettings(save_history=True, history_frequency=1, maxloop=20)
    return topo.optimize(lesson(4), settings)


@pytest.fixture
def show(open_page, tmp_path):
    def go(*drawings, **options):
        path = tmp_path / "page.html"
        if len(drawings) == 1:
            drawings[0].save(path)
        else:
            path.write_text(pages.document("".join(d._fragment() for d in drawings), "many", "auto"), "utf-8")
        page = open_page(path.as_uri(), **options)
        page.wait_for_function(READY)
        return page

    return go


def picture(page, number=0):
    """What a canvas shows, as greys between 0 and 1. Clear pixels are white."""
    data = page.locator(".pt3d canvas").nth(number).evaluate("c => c.toDataURL()").split(",")[1]
    image = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGBA")
    paper = Image.new("RGBA", image.size, "#fff")
    return np.asarray(Image.alpha_composite(paper, image).convert("L")) / 255


def drag(page, dx, dy, number=0):
    box = page.locator(".pt3d canvas").nth(number).bounding_box()
    x, y = box["x"] + 300, box["y"] + 200
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx, y + dy, steps=4)
    page.mouse.up()
    page.wait_for_timeout(200)


def test_turns_and_comes_back(show, solved):
    page = show(solved.draw())
    first = picture(page)
    drag(page, 120, 40)
    turned = picture(page)
    assert np.abs(turned - first).mean() > 0.02
    page.locator(".pt3d canvas").dblclick()
    for _ in range(40):  # half a second, and longer on a busy computer
        page.wait_for_timeout(250)
        if np.abs(picture(page) - first).max() < 0.02:
            break
    assert np.abs(picture(page) - first).max() < 0.02
    assert not page.errors and [url[:5] for url in page.asked] == ["file:"]


def test_replay(show, solved):
    page = show(solved.draw())
    caption, last = page.locator(".count"), picture(page)
    words = caption.inner_text()
    assert words.endswith("replay")
    page.get_by_role("button", name="replay").click()
    page.wait_for_function("document.querySelector('.count').textContent.startsWith('update')")
    assert np.abs(picture(page) - last).mean() > 0.01
    page.wait_for_function("document.querySelector('.count').textContent.endsWith('replay')", timeout=20000)
    assert caption.inner_text() == words
    np.testing.assert_allclose(picture(page), last, atol=0.01)


def test_steep_views_stay_on_the_page(show):
    page = show(topo.draw(topo.Problem.from_cells(topo.Box(60, 20, 4), volume_fraction=0.4)))
    for azimuth, elevation in ((0, 89), (30, 60), (90, -89)):
        page.evaluate(f"document.querySelector('.pt3d').pytopo3d.turn({azimuth}, {elevation})")
        shown = picture(page)
        shown[-75:, :75] = 1  # the small axes in the corner
        marks = np.argwhere(shown < 0.8)
        assert marks.min() > 5 and marks[:, 0].max() < 434 and marks[:, 1].max() < 832
        assert np.ptp(marks, axis=0).max() > 300


def test_letters_stay_on_the_page_from_every_side(show):
    p = topo.Problem(topo.Box(8, 8, 24), volume_fraction=0.4)
    p.fix(p.domain.faces("zmin"), "yz")
    page = show(topo.draw(p))
    frame = page.locator(".pt3d > div").bounding_box()
    for azimuth in range(-180, 180, 40):
        for elevation in (-70, -2, 28, 80):
            page.evaluate(f"document.querySelector('.pt3d').pytopo3d.turn({azimuth}, {elevation})")
            letters = page.locator(".pt3d i").evaluate_all(
                "all => all.filter(e => e.style.opacity == 1).map(e => { const b = e.getBoundingClientRect(); return [b.x, b.y, b.right, b.bottom]; })"
            )
            x0, y0, x1, y1 = np.array(letters).T
            assert len(letters) >= 3 and x0.min() > frame["x"] - 1 and x1.max() < frame["x"] + frame["width"] + 1
            assert y0.min() > frame["y"] - 2 and y1.max() < frame["y"] + frame["height"] + 2


def test_passage_is_free_when_the_run_begins(show, solved):
    """The space has a dark outline around the open end of the passage, where a closed one
    would show no more than the dashes of the passage itself."""
    drawing = solved.draw()
    page = show(drawing)
    page.evaluate("document.querySelector('.pt3d').pytopo3d.moment(1.49)")
    full, shown = picture(page), []
    s = drawing._stage
    for z in np.linspace(2.4, 3.6, 25):  # up the near corner of its front end
        right, up, _ = s.axes @ (np.array([7, 0, z]) - s.middle) * s.scale
        x, y = round(s.width / 2 + right), round(s.height / 2 - up - s.up)
        shown.append(full[y, x - 3 : x + 4].min() < 0.4)
    assert np.mean(shown) > 0.9 and not page.errors


def test_twenty_drawings_share_one_stage(show):
    drawings = [topo.draw(lesson(n % 2 * 3 + 1), np.full((4, 12, 6), 0.9)) for n in range(20)]
    page = show(*drawings)
    page.wait_for_timeout(1000)
    dark = [(picture(page, n) < 0.5).sum() for n in range(20)]
    assert min(dark) > 1000
    page.evaluate("window.pytopo3dStage.gl.getExtension('WEBGL_lose_context').loseContext()")
    page.wait_for_timeout(300)
    assert [(picture(page, n) < 0.5).sum() for n in range(20)] == dark  # each keeps its last picture
    before = picture(page, 0)
    page.locator(".pt3d canvas").first.scroll_into_view_if_needed()
    drag(page, 80, 0)
    assert np.abs(picture(page, 0) - before).mean() > 0.01  # and draws again on a new stage
    assert not page.errors


def test_follows_a_dark_page(show, solved):
    page = show(solved.draw(), color_scheme="dark")
    assert "dark" in page.locator(".pt3d").get_attribute("class")
    shot = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
    assert shot.getpixel((5, 5)) == shot.getpixel((60, 60)) == (13, 17, 23)  # no visible frame
    assert page.locator(".pt3d p").evaluate("e => getComputedStyle(e).color") == "rgb(255, 255, 255)"
    light = show(solved.draw(theme="light"), color_scheme="dark")
    assert "dark" not in light.locator(".pt3d").get_attribute("class")


def test_without_scripts(open_page, solved, tmp_path):
    path = solved.draw().save(tmp_path / "page.html")
    page = open_page(path.as_uri(), java_script_enabled=False)
    image = page.locator(".pt3d img")
    assert image.is_visible() and image.bounding_box()["width"] == 838
    assert "1 load + 1 support + 1 passage" in page.locator(".pt3d p").inner_text()
    assert page.get_by_role("button").count() == 0


def test_gives_way_when_it_leaves_the_page(show, solved):
    """Notebooks take outputs off the page and put them back."""
    page = show(solved.draw())
    first = picture(page)
    page.evaluate("window.kept = document.querySelector('.pt3d'); window.place = kept.parentNode; kept.remove()")
    page.wait_for_timeout(200)
    page.evaluate("place.append(kept)")
    page.wait_for_timeout(300)
    np.testing.assert_allclose(picture(page), first, atol=0.01)
    drag(page, 100, 0)
    assert np.abs(picture(page) - first).mean() > 0.02 and not page.errors


def test_front_view_shows_all_sides_of_the_space(show):
    inside = np.ones((6, 12, 6), bool)
    inside[:, :2] = False  # a box, but not the whole one
    rho = np.zeros(inside.shape)
    rho[2:4, 4:6, 2:4] = 1
    drawing = topo.draw(topo.Problem(topo.Grid(inside), volume_fraction=0.4), rho, view=(0, 0))
    page, half = show(drawing), 3 * drawing._stage.scale
    shown, middle = picture(page), np.array([220, 419])
    for axis in (0, 1):
        for way in (-1, 1):
            at = [slice(int(m - half / 2), int(m + half / 2)) for m in middle]
            at[axis] = slice(round(middle[axis] + way * half) - 3, round(middle[axis] + way * half) + 4)
            assert (shown[tuple(at)].min(axis) < 0.9).mean() > 0.95


def turned(name):
    """Torques: loads on parts of a face, faces seen from their sides, a hole, and a design that hides one."""
    if name == "turned hole":
        p, x, y, _ = block(30, 20, 8, inside=lambda x, y, z: np.hypot(x - 15, y - 10) > 5)
        p.torque(wall(p, np.hypot(x - 15, y - 10) < 5), (0, 0, 1))
        return topo.draw(p)
    if name == "turned behind a wall":
        p, x, y, z = block(24, 24, 16, inside=lambda x, y, z: (z < 6) | ((y < 5) & (x < 14)))
        p.torque(wall(p, (y > 6) & (np.abs(z - 6.5) < 0.1), [(0, 0, -1)]), (0, 0, 1))
        return topo.draw(p, p.domain.inside.astype(float), view=(-80, 6))
    p, x, y, z = block(24, 24, 10)
    top = lambda where: p.domain.faces("zmax", where=where)
    p.torque(top((x < 12) & (y < 12)), (0, 0, 1))
    p.torque(top((x > 12) & (y > 12)), (0.2, 1, 0))
    p.force(top((x < 12) & (y < 12)), total=(0, 0, -1))
    p.force(top((x > 12) & (y < 12)), total=(0, 0, -1))
    p.torque(p.domain.faces("xmin"), (1, 0, 0))  # behind the space
    p.torque(top((x < 7) | (y > 17)), (0, 0, -1))
    view = (35, 4) if name.endswith("from the side") else (0, 0) if name.endswith("from the front") else (-55, 28)
    rho = np.clip(1.2 - np.hypot(x - 12, y - 12) / 30, 0, 1) * (z > 2)
    return topo.draw(p, rho if "design" in name else None, view=view)


UNUSUAL = ["loaded rim", "held rim", "held ring", "held bore", "held slope", "held twice"]
TURNED = ["turned", "turned hole", "turned design", "turned behind a wall"]
TURNED += ["turned, from the side", "turned design, from the front"]
OTHERS = {"tall and sliding": (0.002, 0.2), "one point": (0.001, 0.15), "dark": (0.0011, 0.2)}


@pytest.mark.parametrize("name", ["lesson 1", "lesson 3", "lesson 4", "rotor", "pedestal", "mbb", *UNUSUAL, *TURNED, *OTHERS])
def test_same_picture_as_the_file(show, name):
    """view.js and picture.py draw the same things at the same places."""
    mean, most = OTHERS.get(name, (0.008, 0.35))  # dense hatching differs more
    if name.startswith("lesson"):
        problem = lesson(int(name[-1]))
        z = np.indices((4, 12, 6))[2]
        drawing = topo.draw(problem, np.where(problem.obstacle_mask, 0, np.clip(0.2 + z / 5, 0, 1)))
    elif name == "one point":
        problem = topo.Problem(topo.Box(12, 4, 8), volume_fraction=0.4)
        problem.fixed_dofs[2, 6, 0] = True
        problem.nodal_forces[2, 12, 4] = [1, 0, 0.0224]  # a very short arrow
        drawing = topo.draw(problem, view=(0, 0))
    elif name == "tall and sliding":
        problem = topo.Problem(topo.Box(8, 8, 24), volume_fraction=0.4)
        problem.fix(problem.domain.faces("zmin"), "yz")
        drawing = topo.draw(problem)
    elif name == "dark":
        z = np.indices((4, 12, 6))[2]
        drawing = topo.draw(lesson(1), np.clip(0.2 + z / 5, 0, 1), theme="dark")
    elif name in TURNED:
        drawing = turned(name)
    else:
        drawing = topo.draw(unusual(name) if name in UNUSUAL else topo.benchmark(name)[0])
    page = show(drawing)
    shot = Image.open(io.BytesIO(page.locator(".pt3d > div").screenshot()))  # with the letters
    screen = np.asarray(shot.convert("L")) / 255
    file = np.asarray(drawing._picture(drawing._screen, 1).convert("L")) / 255
    assert screen.shape == file.shape
    screen, file = (gaussian_filter(a, 1.5) for a in (screen, file))
    screen[-75:, :75] = file[-75:, :75]  # only the page has axes
    assert np.abs(screen - file).mean() < mean
    assert np.abs(screen - file).max() < most
