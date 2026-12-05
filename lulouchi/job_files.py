"""Atomic local JSON records shared by training and preparation."""

import json
import os
from pathlib import Path
import tempfile


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        try:
            json.dump(data, stream, allow_nan=False, indent=2)
            stream.close()
            os.replace(stream.name, path)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def load(path):
    return json.loads(path.read_text())
