"""Score the CSS on the MNIST test set.

    python tools/evaluate.py                  # NumPy copy of the network: fast
    python tools/evaluate.py --browser 10000  # the real CSS in Chrome: some minutes

The browser run uses JavaScript only to put images in and to read the results.
Set CHROME to the path of a browser if Playwright did not install one.
"""
import argparse, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from data import ROOT, binary, load, pool
from model import load_model, predict

JS = """async images => {
  const net = document.querySelector('.mnist'), out = [];
  for (const im of images) {
    im.forEach((v, i) => net.parentNode.style.setProperty('--p' + i, v));
    const t = performance.now();
    const digit = +getComputedStyle(net).getPropertyValue('--digit');
    out.push([digit, performance.now() - t]);
  }
  return out;
}"""


def browser(name, images):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROME"))
        page = b.new_page()
        page.set_content("<div><div class=mnist></div></div>")
        page.add_style_tag(path=str(ROOT / f"dist/{name}.css"))
        out = []
        for i in range(0, len(images), 100):
            out += page.evaluate(JS, images[i:i + 100].reshape(-1, 196).round(2).tolist())
        b.close()
    return np.array(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--browser", type=int, default=0, metavar="N", help="use the first N test images in Chrome")
    a.add_argument("--jobs", type=int, default=4)
    a = a.parse_args()
    x, y = load("t10k")
    gray = pool(x)
    for name in ("mnist", "mnist-small"):
        model = load_model(name)
        for kind, im in (("gray", gray), ("on/off", binary(gray))):
            ref = predict(model, im).argmax(1)
            print(f"{name}, {kind}: NumPy {np.mean(ref == y) * 100:.2f}%", flush=True)
            if n := a.browser:
                t = time.time()
                with ThreadPoolExecutor(a.jobs) as ex:
                    r = np.concatenate(list(ex.map(lambda q: browser(name, q), np.array_split(im[:n], a.jobs))))
                print(f"  Chrome {np.mean(r[:, 0] == y[:n]) * 100:.2f}% on {n} images, same answer as NumPy on "
                      f"{np.sum(r[:, 0] == ref[:n])}, median {np.median(r[:, 1]):.0f} ms for each image, "
                      f"{time.time() - t:.0f} s total", flush=True)
