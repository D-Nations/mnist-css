"""Convert the weights of a small ONNX model directly to CSS. No training.

    python tools/onnx2css.py model/mnist-12.onnx dist/mnist.css --selector .mnist

Each number in the network is a registered custom property (@property, syntax
"<number>"), so the browser calculates it one time. Each weight is a number in a
sum:

    --b7:max(0,.0123 + .456*var(--g91) - .0789*var(--g92) ...)

The conditionals are max() functions: ReLU is max(0, x), max-pooling is
max(a, b, c, d), and argmax compares each score with the highest score.

Operators: Conv, MatMul, Gemm, Add (of a constant), Relu, MaxPool, Reshape,
Flatten and Softmax (as the last one). Other operators stop with an error.
"""
import argparse, itertools, math, pathlib
import numpy as np
import onnx
from onnx import helper, numpy_helper


def num(v, decimals):
    s = f"{v:.{max(0, decimals)}f}"
    s = s.rstrip("0").rstrip(".") if "." in s else s
    s = s.replace("0.", ".", 1) if s.startswith(("0.", "-0.")) else s
    return "0" if s in ("", "-", "-0", "-.") else s


class Name(str):
    """A value that is a CSS property."""


class Sum:
    """bias + the sum of weight * property. Not in the CSS until a layer uses it."""

    def __init__(self, names, weights, bias, decimals):
        self.names, self.weights, self.bias, self.decimals = names, weights, bias, decimals


class Max:
    """max() of a list of sums. relu adds 0 to the list."""

    def __init__(self, sums, relu):
        self.sums, self.relu = sums, relu


class Converter:
    def __init__(self, digits=3):
        self.digits = digits  # significant digits of the largest weight in each layer
        self.props, self.decls, self.terms = [], [], 0
        self.letters = iter("abcdfhijklmnoqruvwxz")  # not e, g, s, y: other names use them

    def register(self, name, inherits=False, syntax="<number>"):
        self.props.append(f'@property --{name}{{syntax:"{syntax}";inherits:{str(inherits).lower()};initial-value:0}}')
        return Name(name)

    def declare(self, name, value, **kw):
        self.decls.append(f"--{self.register(name, **kw)}:{value}")
        return Name(name)

    def text(self, s):
        if isinstance(s, Name):
            return f"var(--{s})"
        out = ""
        for n, w in zip(s.names, s.weights):
            w = num(w, s.decimals)
            if w != "0":
                sign, w = ("-", w[1:]) if w[0] == "-" else ("+", w)
                out += f" {sign} " + (f"var(--{n})" if w == "1" else f"{w}*var(--{n})")
                self.terms += 1
        return num(s.bias, s.decimals + 1) + out

    def value(self, v):
        if isinstance(v, Max):
            parts = (["0"] if v.relu else []) + [self.text(s) for s in v.sums]
            return f"max({','.join(parts)})"
        return f"calc({self.text(v)})"

    def use(self, tensor, layer, i):
        """The property of element i. This puts the value into the CSS at its first use.
        So the CSS does not have values that no layer reads."""
        if not isinstance(tensor.flat[i], Name):
            tensor.flat[i] = self.declare(f"{layer}{i}", self.value(tensor.flat[i]))
        return tensor.flat[i]

    # Layers. A tensor is a NumPy array of objects.

    def decimals(self, w):
        return self.digits - 1 - math.floor(math.log10(np.abs(w).max()))

    def linear(self, x, w):
        """x: n values, w: (n, m) weights. Gives m sums."""
        layer, d = next(self.letters), self.decimals(w)
        names = [self.use(x, layer, i) for i in range(x.size)]
        return tensor([Sum(names, col, 0.0, d) for col in w.T], (1, w.shape[1]))

    def conv(self, x, w, stride, pads, groups):
        if groups != 1:
            raise SystemExit("Conv with groups is not supported.")
        layer, d = next(self.letters), self.decimals(w)
        _, c, h, wd = x.shape
        o, _, kh, kw = w.shape
        oh = (h + pads[0] + pads[2] - kh) // stride[0] + 1
        ow = (wd + pads[1] + pads[3] - kw) // stride[1] + 1

        def lazy(k, r, s):
            def make():
                names, weights = [], []
                for i, a, b in itertools.product(range(c), range(kh), range(kw)):
                    y, z = r * stride[0] - pads[0] + a, s * stride[1] - pads[1] + b
                    if 0 <= y < h and 0 <= z < wd:
                        names.append(self.use(x, layer, (i * h + y) * wd + z))
                        weights.append(w[k, i, a, b])
                return names, weights
            return make

        return tensor([LazySum(lazy(k, r, s), d) for k in range(o) for r in range(oh) for s in range(ow)], (1, o, oh, ow))

    def add(self, x, b):
        b = np.broadcast_to(b, x.shape)
        for i, v in enumerate(x.flat):
            if not isinstance(v, Sum):
                raise SystemExit("Add is supported only after Conv or MatMul.")
            v.bias += float(b.flat[i])
        return x

    def relu(self, x):
        for i, v in enumerate(x.flat):
            if isinstance(v, Max):
                v.relu = True
            else:
                x.flat[i] = Max([v], True)
        return x

    def maxpool(self, x, k, stride):
        _, c, h, wd = x.shape
        oh, ow = (h - k[0]) // stride[0] + 1, (wd - k[1]) // stride[1] + 1
        out = []
        for i, r, s in itertools.product(range(c), range(oh), range(ow)):
            block = x[0, i, r * stride[0]:r * stride[0] + k[0], s * stride[1]:s * stride[1] + k[1]].flat
            sums, relu = [], False
            for v in block:
                sums += v.sums if isinstance(v, Max) else [v]
                relu |= isinstance(v, Max) and v.relu
            out.append(Max(sums, relu))
        return tensor(out, (1, c, oh, ow))

    def outputs(self, scores):
        """--digit is the index of the highest score, and --y0, --y1 ... are the
        softmax probabilities."""
        s = [self.use(scores, "s", i) for i in range(scores.size)]
        top = self.declare("top", f"max({','.join(f'var(--{n})' for n in s)})")
        # sign(top - score) is 0 for the winner and 1 for each other score.
        self.declare("digit", "calc(" + " + ".join(f"{i}*(1 - sign(var(--{top}) - var(--{n})))"
                     for i, n in enumerate(s) if i) + ")", inherits=True, syntax="<integer>")
        e = [self.declare(f"e{i}", f"exp(var(--{n}) - var(--{top}))") for i, n in enumerate(s)]
        total = self.declare("total-e", "calc(" + " + ".join(f"var(--{n})" for n in e) + ")")
        for i, n in enumerate(e):
            self.declare(f"y{i}", f"calc(var(--{n})/var(--{total}))", inherits=True)


class LazySum(Sum):
    """A sum that finds its inputs only when a layer uses it."""

    def __init__(self, make, decimals):
        self.make, self.bias, self.decimals = make, 0.0, decimals

    names = property(lambda self: self.inputs()[0])
    weights = property(lambda self: self.inputs()[1])

    def inputs(self):
        if not hasattr(self, "cache"):
            self.cache = self.make()
        return self.cache


def tensor(values, shape):
    a = np.empty(len(values), object)
    a[:] = values
    return a.reshape(shape)


def attributes(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def conv_pads(a, shape, kernel, stride):
    mode = a.get("auto_pad", b"NOTSET").decode()
    if mode == "VALID":
        return [0] * 4
    if mode == "NOTSET":
        return a.get("pads", [0] * 4)
    total = [max(0, (math.ceil(n / s) - 1) * s + k - n) for n, k, s in zip(shape, kernel, stride)]
    small = [t // 2 for t in total]
    large = [t - q for t, q in zip(total, small)]
    return small + large if mode == "SAME_UPPER" else large + small


def convert(path, selector, digits=3):
    graph = onnx.load(path).graph
    css = Converter(digits)
    values = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    source = next(i for i in graph.input if i.name not in values)
    shape = [d.dim_value or 1 for d in source.type.tensor_type.shape.dim]
    n = math.prod(shape)
    values[source.name] = tensor([css.register(f"g{i}", inherits=True) for i in range(n)], shape)
    for node in graph.node:
        a = attributes(node)
        x = [values[i] for i in node.input if i]
        op = node.op_type
        constant = all(v.dtype != object for v in x)
        if op in ("Reshape", "Flatten"):
            y = x[0].reshape([int(v) for v in x[1]]) if op == "Reshape" else x[0].reshape(x[0].shape[0], -1)
        elif op == "Constant":
            y = numpy_helper.to_array(a["value"])
        elif constant:
            raise SystemExit(f"{op} of constants is not supported.")
        elif op == "Conv":
            k, stride = x[1].shape[2:], a.get("strides", [1, 1])
            if any(v != 1 for v in a.get("dilations", [1, 1])):
                raise SystemExit("Conv with dilation is not supported.")
            y = css.conv(x[0], x[1], stride, conv_pads(a, x[0].shape[2:], k, stride), a.get("group", 1))
            y = css.add(y, x[2][None, :, None, None]) if len(x) > 2 else y
        elif op == "MatMul" and x[1].dtype != object:
            y = css.linear(x[0], x[1])
        elif op == "Gemm" and not a.get("transA"):
            y = css.linear(x[0], a.get("alpha", 1.0) * (x[1].T if a.get("transB") else x[1]))
            y = css.add(y, a.get("beta", 1.0) * x[2]) if len(x) > 2 else y
        elif op == "Add" and (x[0].dtype == object) != (x[1].dtype == object):
            y = css.add(*(x if x[0].dtype == object else x[::-1]))
        elif op == "Relu":
            y = css.relu(x[0])
        elif op == "MaxPool" and not any(a.get("pads", [0])) and a.get("auto_pad", b"NOTSET") == b"NOTSET":
            y = css.maxpool(x[0], a["kernel_shape"], a.get("strides", [1, 1]))
        elif op in ("Softmax", "LogSoftmax") and node is graph.node[-1]:
            y = x[0]
        else:
            raise SystemExit(f"The operator {op} is not supported here.")
        values[node.output[0]] = y
    out = values[graph.output[0].name]
    css.outputs(out)
    text = (f"/* Made by tools/onnx2css.py from {pathlib.Path(path).name}: do not edit.\n"
            f"   Input: --g0 to --g{n - 1}, an image of {' x '.join(map(str, shape[-2:]))}, row by row.\n"
            f"   Output on {selector} and its children: --digit, and the probabilities --y0 to --y{out.size - 1}. */\n"
            + "\n".join(css.props) + f"\n{selector}{{\n" + ";\n".join(css.decls) + "}\n")
    print(f"{pathlib.Path(path).name}: {css.terms} multiplications, {len(text) / 1e6:.1f} MB of CSS")
    return text


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("out")
    p.add_argument("--selector", default=".model")
    p.add_argument("--digits", type=int, default=3, help="significant digits of the weights")
    a = p.parse_args()
    pathlib.Path(a.out).write_text(convert(a.model, a.selector, a.digits))
