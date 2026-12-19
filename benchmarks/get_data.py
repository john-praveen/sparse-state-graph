"""Downloads TinyShakespeare (about 1.1 MB) into data/tinyshakespeare.txt."""
import os
import urllib.request

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
TARGET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "tinyshakespeare.txt")

if os.path.exists(TARGET):
    print("already there:", os.path.normpath(TARGET))
else:
    os.makedirs(os.path.dirname(TARGET), exist_ok=True)
    urllib.request.urlretrieve(URL, TARGET)
    print("downloaded", os.path.getsize(TARGET), "bytes to", os.path.normpath(TARGET))
