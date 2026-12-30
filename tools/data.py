"""Download MNIST, check it, and make the 14x14 images that the CSS uses."""
import gzip, hashlib, pathlib, urllib.request
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
INK = 0.4  # a 14x14 cell is "on" in the binary images if its gray level is above this


def _read(name):
    DATA.mkdir(exist_ok=True)
    path = DATA / name
    if not path.exists():
        urllib.request.urlretrieve(URL + name, path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FILES[name]:
        raise SystemExit(f"{path} has the wrong SHA-256. Delete it and try again.")
    return gzip.decompress(raw)


def load(split):
    """split is 'train' or 't10k'. Gives images (n, 28, 28) from 0 to 1, and labels."""
    x = np.frombuffer(_read(f"{split}-images-idx3-ubyte.gz"), np.uint8, offset=16)
    y = np.frombuffer(_read(f"{split}-labels-idx1-ubyte.gz"), np.uint8, offset=8)
    return x.reshape(-1, 28, 28).astype(np.float32) / 255, y.astype(np.int64)


def pool(x):
    """28x28 to 14x14: the mean of each 2x2 block, with two decimals as in the CSS."""
    return x.reshape(-1, 14, 2, 14, 2).mean((2, 4)).round(2)


def binary(x14):
    return (x14 > INK).astype(np.float32)
