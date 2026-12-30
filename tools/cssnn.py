"""Write a trained neural network as CSS. This file knows nothing about MNIST.

Each value is a registered custom property (@property, syntax "<number>"), so
the browser calculates it one time and does not copy long expressions.

A layer takes a list of property names and gives a list of new names:

    css = Css()
    x = css.inputs("p", 196)
    h = css.dense("h", x, weights, bias, relu=True)
    y = css.dense("s", h, weights2, bias2, inherits=True)
    css.argmax("digit", y)
    text = css.properties() + ".net{" + css.declarations() + "}"

The conditionals are max() functions: ReLU is max(0, x), max-pooling is
max(a, b, c, d), and argmax compares each score with the highest score.
"""


def num(v, digits):
    s = f"{v:.{digits}f}".rstrip("0").rstrip(".")
    s = s.replace("0.", ".", 1) if s.startswith(("0.", "-0.")) else s
    return "0" if s in ("", "-", "-0") else s


class Css:
    def __init__(self, digits=2):
        self.digits = digits
        self.props, self.decls, self.terms = [], [], 0

    def register(self, name, inherits=False, syntax="<number>"):
        self.props.append(f'@property --{name}{{syntax:"{syntax}";inherits:{str(inherits).lower()};initial-value:0}}')
        return name

    def declare(self, name, value, **kw):
        self.decls.append(f"--{self.register(name, **kw)}:{value}")
        return name

    def inputs(self, prefix, n):
        return [self.register(f"{prefix}{i}", inherits=True) for i in range(n)]

    def weighted_sum(self, names, weights, bias):
        out = ""
        for n, w in zip(names, weights):
            w = num(w, self.digits)
            if w == "0":
                continue
            sign, w = ("-", w[1:]) if w[0] == "-" else ("+", w)
            out += f" {sign} " + (f"var(--{n})" if w == "1" else f"{w}*var(--{n})")
            self.terms += 1
        b = num(bias, self.digits + 1)
        return (b if b != "0" or not out else "0") + out

    def dense(self, prefix, x, w, b, relu=False, inherits=False):
        f = "max(0,{})" if relu else "calc({})"
        return [self.declare(f"{prefix}{i}", f.format(self.weighted_sum(x, row, b[i])), inherits=inherits)
                for i, row in enumerate(w)]

    def conv_relu(self, prefix, x, shape, w, b, pool=1):
        """Convolution without padding, ReLU, then optional max-pooling.

        x has the shape (channels, height, width), and w has the shape
        (out channels, in channels, k, k). ReLU and pooling become one max().
        """
        c, h, wd = shape
        k = len(w[0][0])
        oh, ow = (h - k + 1) // pool, (wd - k + 1) // pool
        out = []
        for o, kernel in enumerate(w):
            flat = [v for ch in kernel for row in ch for v in row]
            for r in range(oh):
                for s in range(ow):
                    sums = []
                    for dr in range(pool):
                        for ds in range(pool):
                            r0, s0 = r * pool + dr, s * pool + ds
                            names = [x[(i * h + r0 + a) * wd + s0 + e]
                                     for i in range(c) for a in range(k) for e in range(k)]
                            sums.append(self.weighted_sum(names, flat, b[o]))
                    out.append(self.declare(f"{prefix}{len(out)}", f"max(0,{','.join(sums)})"))
        return out, (len(w), oh, ow)

    def softmax(self, prefix, x):
        """Probabilities from 0 to 1. Subtract the maximum first, so exp() is safe."""
        top = self.declare(f"{prefix}-max", f"max({','.join(f'var(--{n})' for n in x)})")
        e = [self.declare(f"{prefix}-e{i}", f"exp(var(--{n}) - var(--{top}))") for i, n in enumerate(x)]
        total = self.declare(f"{prefix}-sum", "calc(" + " + ".join(f"var(--{n})" for n in e) + ")")
        return [self.declare(f"{prefix}{i}", f"calc(var(--{n})/var(--{total}))", inherits=True) for i, n in enumerate(e)]

    def argmax(self, name, x):
        """The index of the highest value, as an integer that counter-reset can use.

        sign(top - x) is 0 for the winner and 1 for each other value.
        """
        top = self.declare(f"{name}-max", f"max({','.join(f'var(--{n})' for n in x)})")
        hit = " + ".join(f"{i}*(1 - sign(var(--{top}) - var(--{n})))" for i, n in enumerate(x) if i)
        return self.declare(name, f"calc({hit})", inherits=True, syntax="<integer>")

    def properties(self):
        return "\n".join(self.props) + "\n"

    def declarations(self):
        return ";\n".join(self.decls)
