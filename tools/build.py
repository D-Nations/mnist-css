"""Write dist/: the network as CSS, and a demo page that has no JavaScript."""
import base64, struct, zlib
from data import ROOT, test_set
from onnx2css import Converter, convert

W = 28
N = W * W
# The brush: a cell that the mouse touches is 1, and its neighbors get part of the ink.
SIDE, CORNER = 0.75, 0.4
SHIFT = 6  # the largest move, in cells, when the page centers the digit


def png(img):
    """A small gray PNG with transparency as the ink, as a data URL."""
    rows = b"".join(b"\0" + bytes(v for a in r for v in (0, int(a * 255))) for r in img)
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, W, 8, 4, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(data).decode()


def total(names):
    return " + ".join(f"var(--{n})" for n in names)


def brush(css):
    """--ink0 ... from the path --p0 ...: the highest of the cell and its neighbors."""
    for i in range(N):
        r, c = divmod(i, W)
        near = lambda *steps: ",".join(f"var(--p{(r + a) * W + c + b})" for a, b in steps
                                       if 0 <= r + a < W and 0 <= c + b < W)
        css.declare(f"ink{i}", f"max(var(--p{i}),{SIDE}*max({near((-1, 0), (1, 0), (0, -1), (0, 1))}),"
                               f"{CORNER}*max({near((-1, -1), (-1, 1), (1, -1), (1, 1))}))")


def center(css):
    """--g0 ... from --ink0 ...: move the center of mass to the center of the grid.

    The MNIST images have this property, and the network needs it. CSS calculates
    the distance and rounds it. Then exactly one of the switches --down-6 ...
    --down6 is 1, and the others are 0. The same applies to --right.
    """
    css.declare("total", f"calc({total(f'ink{i}' for i in range(N))})", inherits=True)
    for way, line in (("down", lambda k: range(k * W, k * W + W)), ("right", lambda k: range(k, N, W))):
        sums = [css.declare(f"{way}-sum{k}", f"calc({total(f'ink{i}' for i in line(k))})") for k in range(W)]
        mass = " + ".join(f"{k}*var(--{n})" for k, n in enumerate(sums) if k)
        css.declare(way, f"clamp({-SHIFT},round({W // 2} - ({mass})/max(.001,var(--total))),{SHIFT})")
        for s in range(-SHIFT, SHIFT + 1):
            css.declare(f"{way}{s}", f"max(0,1 - max(var(--{way}) - {s},{s} - var(--{way})))".replace("- -", "+ "))
    for i in range(N):
        css.declare(f"mid{i}", "calc(" + " + ".join(f"var(--down{s})*var(--ink{i - s * W})"
                    for s in range(-SHIFT, SHIFT + 1) if 0 <= i - s * W < N) + ")")
    for i in range(N):
        css.decls.append(f"--g{i}:calc(" + " + ".join(f"var(--right{s})*var(--mid{i - s})"
                         for s in range(-SHIFT, SHIFT + 1) if 0 <= i % W - s < W) + ")")


def demo_css(samples):
    path, ink, mid = Converter(), Converter(), Converter()
    for i in range(N):
        path.register(f"p{i}", inherits=True)
    brush(ink)
    center(mid)
    out = [(ROOT / "src/demo.css").read_text(), "\n/* From here: made by tools/build.py. */",
           *ink.props, *mid.props]
    # The path of the mouse. :has() is slow, so there is no rule for each of the
    # 784 cells. There are only 28 rules for the rows and 28 rules for the columns:
    # the row and the column below the mouse are 1. The property --p of a cell is
    # row * column. When it becomes 1, the delay is 0, so it changes immediately.
    # To go back to 0, it must wait for a delay of 11 days.
    for i in range(W):
        for name, cell in (("row", f">:nth-child({i + 1}):hover"), ("col", f">*>:nth-child({i + 1}):hover")):
            path.register(f"{name}{i}")
            out.append(f".pad:is(:active,#hover:checked ~ *):has({cell})~.ink{{--{name}{i}:1}}")
    path.register("draw", inherits=True)
    cells = [f"var(--row{i // W})*var(--col{i % W})" for i in range(N)]
    out.append(".ink{" + ";\n".join(f"--p{i}:calc({c})" for i, c in enumerate(cells)))
    out.append(";transition-property:--draw," + ",".join(f"--p{i}" for i in range(N)))
    out.append(";transition-delay:var(--wait,.25s)," + ",".join(f"calc(1000000s*(1 - {c}))" for c in cells) + "}")
    out.append("/* The brush */\n.result{" + ";\n".join(ink.decls) + "}")
    out.append("/* Move the digit to the center */\n.result{" + ";\n".join(mid.decls) + "}")
    for d, img in enumerate(samples):
        values = ";".join(f"--ink{i}:{v:.3g}" for i, v in enumerate(img.flatten()))
        out.append(f"#s{d}:checked~.ink .result{{{values}}}")
        out.append(f"#s{d}:checked~.pad,label[for=s{d}]::before{{--img:url({png(img)})}}")
    for d in range(10):
        out.append(f".bars>:nth-child({d + 1}){{--y:var(--y{d})}}")
    out += path.props
    return "\n".join(out) + "\n"


def html():
    t = (ROOT / "src/demo.html").read_text()
    radios = "".join(f'<input type="radio" name="image" id="s{d}">' for d in range(10))
    labels = "".join(f'<label for="s{d}">Test image of a {d}</label>' for d in range(10))
    for k, v in {"RADIOS": radios, "LABELS": labels, "CELLS": ("<div>" + "<i></i>" * W + "</div>") * W,
                 "BARS": "".join(f"<li>{d}</li>" for d in range(10))}.items():
        t = t.replace("{{" + k + "}}", v)
    return t


if __name__ == "__main__":
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    x, y = test_set()
    notice = ("/* The weights come from mnist-12.onnx in the ONNX Model Zoo (https://github.com/onnx/models),\n"
              "   Apache License 2.0: see model/LICENSE. Changes: rounded, and written as CSS. */\n")
    (dist / "mnist.css").write_text(notice + convert(ROOT / "model/mnist-12.onnx", ".mnist"))
    (dist / "demo.css").write_text(demo_css([x[(y == d).argmax()] for d in range(10)]))
    (dist / "index.html").write_text(html())
    for f in sorted(dist.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1000:.0f} kB, {len(zlib.compress(f.read_bytes(), 9)) / 1000:.0f} kB compressed")
