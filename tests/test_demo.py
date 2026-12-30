"""Draw digits on the demo page with a simulated mouse, and check the answers.

    python tests/test_demo.py

The test reads the answer from the page itself: the CSS counter in .digit.
Set CHROME to the path of a browser if Playwright did not install one.
"""
import os, pathlib, sys
from playwright.sync_api import sync_playwright

DIST = pathlib.Path(__file__).resolve().parent.parent / "dist"
CELL = 24
# Strokes in units of 24 pixels, which is two cells of the 28x28 grid. None lifts the pen.
STROKES = {
    0: [(7, 2), (4, 4), (3.5, 7), (4.5, 10.5), (7, 11.5), (10, 9.5), (10, 5), (7, 2)],
    1: [(7, 2), (7, 12)],
    2: [(4, 4), (6, 2), (9, 3), (9, 6), (6, 9), (3, 12), (10.5, 11.5)],
    3: [(4, 3), (6, 2), (9, 3), (9, 5), (7, 6.5), (9, 8), (9.5, 10), (7, 11.5), (4, 10.5)],
    4: [(4, 2), (3.5, 7), (10, 7), None, (9, 3), (8.5, 12)],
    5: [(10, 2), (5, 2), (4.5, 6), (8, 6), (10, 8), (8.5, 11), (4, 11.5)],
    6: [(8, 2), (5, 5), (4, 9), (6, 11.5), (9, 10.5), (9, 8), (5, 8)],
    7: [(3, 3), (10, 3), (8, 7), (6, 12)],
    8: [(8, 2), (5, 4), (9, 8), (8, 11), (5, 10.5), (5, 8.5), (9, 4), (8, 2)],
    9: [(9, 5), (6, 6), (4.5, 4), (6, 2), (9, 3), (9, 7), (8, 12)],
}
READ = """() => { const c = getComputedStyle(document.querySelector('.mnist'));
  return [+c.getPropertyValue('--digit'), Math.round(c.getPropertyValue('--total')),
          +getComputedStyle(document.querySelector('.digit')).opacity] }"""


def draw(page, strokes, press):
    box = page.locator(".pad").bounding_box()
    down = False
    for point in strokes + [None]:
        if point is None:
            page.mouse.up()
            down = False
            continue
        page.mouse.move(box["x"] + 1 + point[0] * CELL, box["y"] + 1 + point[1] * CELL, steps=10 if down else 1)
        if press and not down:
            page.mouse.down()
        down = True
    page.mouse.move(5, 5)
    page.wait_for_timeout(400)  # the network waits for 0.25 seconds


def main():
    failures = []

    def check(what, got, want):
        ok = got == want
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {got}" + ("" if ok else f", not {want}"))
        ok or failures.append(what)

    for file in DIST.iterdir():
        check(f"JavaScript in {file.name}", "<script" in file.read_text().lower(), False)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROME"))
        context = browser.new_context(viewport={"width": 760, "height": 640})
        page = context.new_page()
        page.goto((DIST / "index.html").as_uri())
        check("blank page: ink and digit opacity", page.evaluate(READ)[1:], [0, 0])
        for press in (True, False):
            if not press:
                page.click("label[for=hover]")
            for digit, strokes in STROKES.items():
                draw(page, strokes, press)
                got, ink, opacity = page.evaluate(READ)
                check(f"{'press' if press else 'hover'}: draw a {digit}", (got, opacity), (digit, 1))
                page.click("button")
                page.mouse.move(5, 5)
                check("  ink after Clear", page.evaluate(READ)[1], 0)
        page.click("label[for=hover]")
        box = page.locator(".pad").bounding_box()
        page.mouse.move(box["x"] + 100, box["y"] + 100)
        page.mouse.down()
        page.mouse.move(box["x"] + 100, box["y"] + 200, steps=10)
        paused = "getComputedStyle(document.querySelector('.pause')).display == 'none'"
        check("the network stops while the button is down", page.evaluate(paused), True)
        page.mouse.up()
        check("it waits after the button is up", page.evaluate(paused), True)
        page.wait_for_timeout(500)
        check("then it runs", page.evaluate(paused), False)
        page.click("button")
        page.click("label[for=hover]")
        for digit in (2, 5, 8):  # small, in the top left corner: the CSS must center it
            draw(page, [p and (p[0] * 0.7 - 0.5, p[1] * 0.7 - 0.5) for p in STROKES[digit]], False)
            check(f"small {digit} in the corner", page.evaluate(READ)[0], digit)
            page.click("button")
            page.mouse.move(5, 5)
        for digit in range(10):
            page.click(f"label[for=s{digit}]")
            check(f"test image of a {digit}", page.evaluate(READ)[0], digit)
        page.click("button")
        check("Clear goes back to the drawing", page.evaluate(READ)[1], 0)
        if len(sys.argv) > 1:  # save screenshots in this folder
            draw(page, STROKES[3], False)
            for name, scheme, width in (("light", "light", 760), ("dark", "dark", 760), ("phone", "light", 380)):
                page.emulate_media(color_scheme=scheme)
                page.set_viewport_size({"width": width, "height": 640 if width > 500 else 940})
                page.screenshot(path=f"{sys.argv[1]}/{name}.png")
        browser.close()
    print(f"{len(failures)} failures")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
