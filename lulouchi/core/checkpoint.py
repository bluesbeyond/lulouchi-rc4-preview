"""Two bounded checkpoint generations, with an atomic manifest as the commit point."""
import hashlib
import json
import os
from pathlib import Path
import tempfile



def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path, write, mode):
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, prefix=".pending-", delete=False) as f:
        try:
            write(f)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(f.name, path)
            sync_directory(path.parent)
        finally:
            Path(f.name).unlink(missing_ok=True)


class Checkpoints:
    def __init__(self, directory, identity):
        self.directory = Path(directory)
        self.identity = identity
        self.index = self.directory / "checkpoints.json"
        self.valid = None

    @property
    def mirror(self):
        return self.directory / "checkpoints.mirror.json"

    def _manifest(self, path):
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict) or not isinstance(data.get("identity"), str):
            raise ValueError("Invalid checkpoint manifest")
        if data["identity"] != self.identity:
            raise RuntimeError("Checkpoint identity differs from this job")
        records = data.get("generations")
        if not isinstance(records, list) or not 1 <= len(records) <= 2:
            raise ValueError("Invalid checkpoint generations")
        seen = set()
        for rec in records:
            slot = rec["slot"]
            if type(slot) is not int or slot not in (0, 1) or slot in seen:
                raise ValueError("Invalid checkpoint slot")
            seen.add(slot)
            if (type(rec["step"]) is not int or rec["step"] < 0 or type(rec["cursor"]) is not int
                    or rec["cursor"] < 0 or not isinstance(rec["sha256"], str) or len(rec["sha256"]) != 64):
                raise ValueError("Invalid checkpoint record")
        return records

    def _publish_index(self, generations):
        manifest = dict(identity=self.identity, generations=generations)
        for path in (self.index, self.mirror):
            atomic_write(path, lambda f: json.dump(manifest, f, allow_nan=False), "w")

    def read(self):
        import torch
        skipped = []
        tried = set()
        had_index = False
        self.repaired_from = None
        for index in (self.index, self.mirror):
            if not index.exists():
                continue
            had_index = True
            try:
                records = self._manifest(index)
            except (ValueError, KeyError, TypeError):
                continue
            for record in records:
                key = record["slot"], record["sha256"]
                if key in tried:
                    continue
                tried.add(key)
                path = self.directory / f"checkpoint-{record['slot']}.pt"
                if not path.is_file() or fingerprint(path) != record["sha256"]:
                    skipped.append(record["step"])
                    continue
                state = torch.load(path, weights_only=True, map_location="cpu")
                if (state["identity"], state["step"], state["cursor"]) != (
                    self.identity, record["step"], record["cursor"]
                ):
                    raise ValueError("Checkpoint metadata disagrees with its manifest")
                self.valid = record
                if skipped or index != self.index:
                    self.repaired_from = index.name
                    self._publish_index([record] if skipped else records)
                return state, skipped
        if had_index or any(self.directory.glob("checkpoint-*.pt")) or (self.directory / "adaptive-steps.sqlite3").exists():
            raise ValueError("No committed generation passed manifest and payload integrity checks; files preserved")
        return None, []

    def commit(self, state):
        import torch
        slot = 1 - self.valid["slot"] if self.valid else 0
        path = self.directory / f"checkpoint-{slot}.pt"
        atomic_write(path, lambda f: torch.save(state, f), "wb")
        record = dict(slot=slot, step=state["step"], cursor=state["cursor"], sha256=fingerprint(path))
        generations = [record, self.valid] if self.valid else [record]
        self._publish_index(generations)
        self.valid = record
        return record
