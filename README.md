# MNIST in CSS

A neural network that reads handwritten digits. CSS does all the calculations.
The page has HTML and CSS, and no JavaScript.

![The demo page reads a drawn 3](screenshot.png)

To try it, download the repository and open `dist/index.html` in Chrome.

We did not train the network. It is a published model,
[mnist-12 from the ONNX Model Zoo](https://github.com/onnx/models/tree/main/validated/vision/classification/mnist).
`tools/onnx2css.py` writes its weights directly into a CSS file.

## Accuracy

| | Test images | Accuracy |
|---|---|---|
| Original ONNX model | all 10,000 | 98.90% |
| Original ONNX model | first 1,000 | 98.40% |
| CSS in Chrome 159 | first 1,000 | 98.50% |

The CSS and the original model gave the same digit for 999 of the 1,000 images. The
small difference comes from the rounded weights.

The CSS has 559,796 multiplications. It is 10.8 MB, or 1.7 MB compressed. One
calculation takes approximately 0.35 seconds.

## How it works

**The network.** The input is the original MNIST size, 28x28 pixels in gray. The
layers are: 8 filters (5x5), ReLU, 2x2 max-pooling, 16 filters (5x5), ReLU, 3x3
max-pooling, and 10 scores.

**The weights.** CSS has no matrix multiplication. So the converter writes each
result as a sum, and each weight is a number in that sum. It keeps three digits of
the largest weight of each layer.

```css
--b0: max(0, -.162 + 1.02*var(--g0) + .55*var(--g1) - .44*var(--g2) + …, …);
```

**The conditionals.** `max(0, x)` is ReLU: if x is less than 0, then 0. The `max()`
of many sums is max-pooling. `sign(highest - score)` finds the highest score.

**The speed.** Each value is a registered property (`@property`, type
`<number>`). So the browser calculates each value one time. Without this, CSS
copies the text of each expression into the next one.

**The drawing.** Each cell shows its own soft dot when `:hover` applies, and a transition
with a delay of 11 days stops the change back. So the ink stays. The Clear button cancels
the transitions. Only one cell changes for each mouse move, so the ink appears immediately.

**The path.** The network needs the ink as numbers. 28 `:has(:hover)` rules find the row of
the mouse, and 28 rules find the column. The property of a cell is row * column, and it
stays 1 because of the same delay. One rule for each of the 784 cells was much slower.

**The gray brush.** For the network, each cell takes `max()` of its own ink, 75% of the ink
of the cells at its sides, and 40% of the ink of the cells at its corners.

**The center.** The digits in MNIST are in the center of the image, and this network
needs that. The page calculates the center of mass of the drawing and rounds the
distance. Then it moves the drawing by a maximum of 6 cells before the network reads it.

**The pause.** While you draw, the network is in a `display: none` element, and the browser
does not calculate it. It starts 0.25 seconds after you release the mouse button. If you
start a new line in that time, it waits again.

## Convert a different model

```sh
python tools/onnx2css.py model.onnx model.css --selector .model
```

```html
<link rel="stylesheet" href="model.css">
<div style="--g0: 0; --g1: .5; …"><div class="model"><b class="answer"></b></div></div>
<style>.answer { counter-reset: d var(--digit) } .answer::before { content: counter(d) }</style>
```

- Input: `--g0`, `--g1` … Output: `--digit`, and the probabilities `--y0`, `--y1` …
- Operators: Conv, MatMul, Gemm, Add (of a constant), Relu, MaxPool, Reshape, Flatten
  and Softmax (as the last one). Only `mnist-12.onnx` is tested.
- Chrome needs approximately 0.6 microseconds for each multiplication. Count them before
  you convert a large model.

## Build and test

```sh
pip install -r requirements.txt && playwright install chromium
python tools/build.py                     # write dist/
python tools/evaluate.py --images 500     # compare the CSS in Chrome with the ONNX model
python tests/test_demo.py                 # draw digits with a simulated mouse
```

## Limits

- The page stops for approximately half a second after each line that you draw.
- Chrome uses more memory with each new calculation: approximately 300 MB after the first
  one and 770 MB after 70. We did not find the cause.
- We tested only Chrome. Firefox and Safari are not tested.
- Safari possibly does not update `:hover` while you hold the mouse button. The
  option "Draw without a mouse button" is for this problem.
- On a touch screen, a tap makes a dot. A drag does not draw.
- If you move the mouse very quickly, the line can have gaps.

## Related work

[cssneuralnets](https://github.com/0xyjad/cssneuralnets),
[css-ml](https://github.com/mickael-btc/css-ml) and
[a CodePen by Bali Balo](https://codepen.io/bali_balo/pen/gOqEmgG) also run
digit networks in CSS.

## License

The code has the [MIT license](LICENSE). The model `model/mnist-12.onnx` comes from the
ONNX Model Zoo and has the [Apache 2.0 license](model/LICENSE). `dist/mnist.css` contains
the weights of that model, rounded and written as CSS.
