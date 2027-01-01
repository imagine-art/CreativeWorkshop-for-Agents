"""Write words.npz: the directions of the built-in words, so that they do not have to be read for every picture.

Run it with the Python of this tool after a change to words.txt:
    .cw/envs/siglip/bin/python providers/siglip/src/make_words.py
"""
import os

import numpy as np

import adapter

if __name__ == "__main__":
    phrases = [phrase for phrase, _, _ in adapter.built_in().values()]
    directions = adapter.read(phrases)
    directions = np.rint(directions / np.abs(directions).max(axis=1, keepdims=True) * 127).astype(np.int8)
    np.savez_compressed(os.path.join(adapter.HERE, "words.npz"), directions=directions, phrases=np.array(phrases))
    print(len(phrases), "words")
