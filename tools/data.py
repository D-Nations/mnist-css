"""Download MNIST and check it."""
import gzip, hashlib, pathlib, urllib.request
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def _read(name):
    DATA.mkdir(exist_ok=True)
    path = DATA / name
    if not path.exists():
        urllib.request.urlretrieve(URL + name, path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FILES[name]:
        raise SystemExit(f"{path} has the wrong SHA-256. Delete it and try again.")
    return gzip.decompress(raw)


def test_set():
    """The 10,000 test images (n, 28, 28) from 0 to 1, and the labels."""
    x = np.frombuffer(_read("t10k-images-idx3-ubyte.gz"), np.uint8, offset=16)
    y = np.frombuffer(_read("t10k-labels-idx1-ubyte.gz"), np.uint8, offset=8)
    return x.reshape(-1, 28, 28).astype(np.float32) / 255, y.astype(np.int64)
