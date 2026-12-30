"""Write dist/: the network as CSS, and a demo page that has no JavaScript."""
import base64, struct, zlib
from cssnn import Css
from data import ROOT, load, pool
from model import DIGITS, load_model

N = 14 * 14


def model_css(name):
    p, b, scale = load_model(name)
    css = Css(DIGITS)
    x = css.inputs("p", N)
    x, shape = css.conv_relu("a", x, (1, 14, 14), p["conv1"], b["conv1"], pool=2)
    x, shape = css.conv_relu("b", x, shape, p["conv2"], b["conv2"])
    s = css.dense("s", x, p["fc"], b["fc"])
    css.argmax("digit", s)
    css.softmax("y", [css.declare(f"t{i}", f"calc({scale}*var(--{n}))") for i, n in enumerate(s)])
    print(f"{name}: {css.terms} multiplications")
    return (f"/* MNIST classifier in CSS. Made by tools/build.py: do not edit.\n"
            f"   Input: --p0 to --p{N - 1}, a 14x14 image, row by row, 0 = paper, 1 = ink.\n"
            f"   Output on .mnist and its children: --digit, and probabilities --y0 to --y9. */\n"
            + css.properties() + ".mnist{\n" + css.declarations() + "}\n")


def png(img):
    """A small gray PNG with transparency as the ink, as a data URL."""
    rows = b"".join(b"\0" + bytes(v for a in r for v in (0, int(a * 255))) for r in img)
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 14, 14, 8, 4, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(data).decode()


def demo_css(samples):
    out = [(ROOT / "src/demo.css").read_text(), "\n/* From here: made by tools/build.py. */"]
    # The drawing. A cell under the mouse sets its property to 1 immediately. To go
    # back to 0, the property must wait for a delay of 11 days. So the ink stays.
    out.append(".ink{transition-property:" + ",".join(f"--p{i}" for i in range(N)) + ";transition-delay:"
               + ",".join(f"var(--d{i},1000000s)" for i in range(N)) + "}")
    for i in range(N):
        out.append(f".pad:is(:active,#hover:checked ~ *):has(>:nth-child({i + 1}):hover)~.ink{{--p{i}:1;--d{i}:0s}}")
        out.append(f".view>:nth-child({i + 1}){{opacity:var(--p{i})}}")
    out.append(".mnist{--total:calc(" + " + ".join(f"var(--p{i})" for i in range(N)) + ")}")
    for d, img in enumerate(samples):
        values = ";".join(f"--p{i}:{v:g}" for i, v in enumerate(img.flatten()))
        out.append(f"#s{d}:checked~.ink>*{{{values}}}")
        out.append(f"label[for=s{d}]::before{{--img:url({png(img)})}}")
    for d in range(10):
        out.append(f".bars>:nth-child({d + 1}){{--y:var(--y{d})}}")
    return "\n".join(out) + "\n"


def html(name):
    t = (ROOT / "src/demo.html").read_text()
    radios = "".join(f'<input type="radio" name="image" id="s{d}">' for d in range(10))
    labels = "".join(f'<label for="s{d}">Test image of a {d}</label>' for d in range(10))
    for k, v in {"MODEL": name, "RADIOS": radios, "LABELS": labels, "CELLS": "<i></i>" * N,
                 "PIXELS": "<b></b>" * N, "BARS": "".join(f"<li>{d}</li>" for d in range(10))}.items():
        t = t.replace("{{" + k + "}}", v)
    return t


if __name__ == "__main__":
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    x, y = load("t10k")
    x = pool(x)
    (dist / "demo.css").write_text(demo_css([x[(y == d).argmax()] for d in range(10)]))
    for name, page in (("mnist", "index.html"), ("mnist-small", "small.html")):
        (dist / f"{name}.css").write_text(model_css(name))
        (dist / page).write_text(html(name))
    for f in sorted(dist.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1000:.0f} kB, {len(zlib.compress(f.read_bytes(), 9)) / 1000:.0f} kB compressed")
