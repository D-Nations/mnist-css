"""Compare the CSS in Chrome with the original ONNX model on the MNIST test set.

    python tools/evaluate.py --images 500    # approximately two minutes
    python tools/evaluate.py --images 10000

The test uses JavaScript only to put images in and to read the results.
Set CHROME to the path of a browser if Playwright did not install one.
"""
import argparse, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import onnxruntime
from data import ROOT, test_set

JS = """async images => {
  const net = document.querySelector('.mnist'), out = [];
  for (const im of images) {
    im.forEach((v, i) => net.parentNode.style.setProperty('--g' + i, v));
    const t = performance.now(), css = getComputedStyle(net);
    const digit = +css.getPropertyValue('--digit');
    const time = performance.now() - t;
    out.push([digit, time, ...Array.from({length: 10}, (_, i) => +css.getPropertyValue('--s' + i))]);
  }
  return out;
}"""


def browser(images):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROME"))
        out = []
        for i in range(0, len(images), 50):  # a new page each time, because the memory use grows
            page = b.new_page()
            page.set_content("<div><div class=mnist></div></div>")
            page.add_style_tag(path=str(ROOT / "dist/mnist.css"))
            out += page.evaluate(JS, images[i:i + 50].reshape(-1, 784).round(4).tolist())
            page.close()
        b.close()
    return np.array(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--images", type=int, default=500)
    a.add_argument("--jobs", type=int, default=2)
    a = a.parse_args()
    x, y = test_set()
    net = onnxruntime.InferenceSession(ROOT / "model/mnist-12.onnx")
    ref = np.concatenate([net.run(None, {net.get_inputs()[0].name: im[None, None]})[0] for im in x])
    print(f"ONNX model: {np.mean(ref.argmax(1) == y) * 100:.2f}% on 10000 images", flush=True)
    n, t = a.images, time.time()
    with ThreadPoolExecutor(a.jobs) as ex:
        r = np.concatenate(list(ex.map(browser, np.array_split(x[:n], a.jobs))))
    ref = ref[:n]
    print(f"CSS in Chrome: {np.mean(r[:, 0] == y[:n]) * 100:.2f}% on the first {n} images "
          f"(ONNX: {np.mean(ref.argmax(1) == y[:n]) * 100:.2f}%)\n"
          f"  same digit as ONNX: {np.sum(r[:, 0] == ref.argmax(1))} of {n}, "
          f"largest score difference {np.abs(r[:, 2:] - ref).max():.3f} (scores: {ref.min():.0f} to {ref.max():.0f})\n"
          f"  median time {np.median(r[:, 1]):.0f} ms for each image, {time.time() - t:.0f} s total")
