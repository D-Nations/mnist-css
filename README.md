# MNIST in CSS

A convolutional neural network that reads handwritten digits. CSS does all the
calculations. The page has HTML and CSS, and no JavaScript.

![The demo page reads a drawn 3](screenshot.png)

To try it, download the repository and open `dist/index.html` in Chrome.

## Accuracy

We measured these values in Chrome 159, with all 10,000 images of the MNIST test set:

| Style sheet | Multiplications | Size (compressed) | Gray images | On/off images | Time for each image |
|---|---|---|---|---|---|
| `mnist.css` | 74,908 | 1.4 MB (217 kB) | **98.84%** | 97.93% | approximately 50 ms |
| `mnist-small.css` | 13,901 | 286 kB (43 kB) | 97.34% | 95.73% | approximately 9 ms |

A drawing on the page is an on/off image: each cell is ink or paper. Your own
digits can give a different accuracy, because they are not MNIST images.

## How it works

**The network.** The input is 14x14 pixels. Then: 12 filters (3x3), ReLU and
2x2 max-pooling, 32 filters (3x3) and ReLU, and 10 scores.

**The conditionals.** A linear model gets approximately 92%. The conditionals
make the difference, and `max()` is the conditional:

```css
--b0: max(0, .299 - .19*var(--a0) - .1*var(--a1) + …);  /* ReLU: if less than 0, then 0 */
--a0: max(0, sum1, sum2, sum3, sum4);                   /* ReLU and max-pooling together */
--digit: calc(1*(1 - sign(var(--digit-max) - var(--s1))) + …);  /* which score is highest? */
```

**The speed.** Each value is a registered property (`@property`, type
`<number>`). So the browser calculates each value one time. Without this, CSS
copies the text of each expression into the next one.

**The drawing.** `:has(:hover)` finds the cell below the mouse and sets its
property to 1. A transition with a delay of 11 days stops the change back to 0.
So the ink stays. The Clear button cancels the transitions.

**The pause.** While you draw, the network is in a `display: none` element. The
browser does not calculate it, and the drawing stays fast.

## Use the network in your page

```html
<link rel="stylesheet" href="mnist.css">
<div style="--p90: 1; --p91: 1; …"><div class="mnist"><b class="answer"></b></div></div>
<style>.answer { counter-reset: d var(--digit) } .answer::before { content: counter(d) }</style>
```

- Input: `--p0` to `--p195`, the 14x14 pixels, row by row. 0 is paper and 1 is ink.
- Output: `--digit`, and the probabilities `--y0` to `--y9`.

## Build it again

```sh
pip install -r requirements.txt && playwright install chromium
python tools/train.py --epochs 60 --out model/mnist.json                       # train (some minutes)
python tools/train.py --epochs 60 --c1 4 --c2 12 --out model/mnist-small.json
python tools/build.py                       # write dist/
python tools/evaluate.py --browser 10000    # score the CSS in Chrome (some minutes)
python tests/test_demo.py                   # draw digits with a simulated mouse
```

`tools/cssnn.py` writes the layers (dense, convolution, max-pooling, softmax and
argmax) and does not depend on MNIST. You can use it for other small models.

## Limits

- We tested only Chrome. Firefox and Safari are not tested.
- Safari possibly does not update `:hover` while you hold the mouse button. The
  option "Draw without a mouse button" is for this problem.
- On a touch screen, tap each cell. A drag does not draw.
- If you move the mouse very quickly, the line can have gaps.

## Related work

[cssneuralnets](https://github.com/0xyjad/cssneuralnets),
[css-ml](https://github.com/mickael-btc/css-ml) and
[a CodePen by Bali Balo](https://codepen.io/bali_balo/pen/gOqEmgG) also run
digit networks in CSS.
