"""Checksums for experiment inputs and saved outputs."""
import hashlib
from pathlib import Path


def sha256(path):
    # Stream large recordings without loading them into memory.
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()
