"""Resume a prepared run from a verified fixed-membership checkpoint."""

from contextlib import closing, contextmanager
import fcntl
import os
import random

from .checkpoint import Checkpoints


@contextmanager
def fit_lock(folder, filename="fit.lock"):
    with (folder / filename).open("a+b") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This prepared run already has a training writer") from exc
        yield


class FitCheckpoints:
    def __init__(self, folder, cfg, group, optimizer, store):
        self.folder, self.cfg = folder, cfg
        self.group, self.optimizer, self.store = group, optimizer, store
        directory = folder / "fit-checkpoints"
        directory.mkdir(exist_ok=True)
        self.files = Checkpoints(directory, cfg["identity"])

    def _publish(self, record):
        staged = self.folder / ".last.pt.pending"
        staged.unlink(missing_ok=True)
        staged.symlink_to(f'fit-checkpoints/checkpoint-{record["slot"]}.pt')
        os.replace(staged, self.folder / "last.pt")

    def commit(self, state, plan):
        import torch

        local = self.group.local
        payload = dict(state, identity=self.cfg["identity"], images=state["cursor"], plan=plan,
                       manifest=self.cfg["manifest"], initial=self.group.members[0]["model"],
                       model=local.model.state_dict(), optimizer=self.optimizer.state_dict(),
                       python_rng=random.getstate(), cpu_rng=torch.get_rng_state(), mps_rng=torch.mps.get_rng_state())
        record = self.files.commit(payload)
        self._publish(record)
        self.store.append("checkpoints", dict(record, images=record["cursor"]))

    def restore(self):
        import torch

        saved, skipped = self.files.read()
        if saved is None:
            raise ValueError("This prepared run has no verified checkpoint to resume")
        self.group.local.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        random.setstate(saved["python_rng"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.mps.set_rng_state(saved["mps_rng"])
        step, cursor = saved["step"], saved["cursor"]
        with closing(self.store.connect()) as db, db:
            latest = db.execute(
                "SELECT json_extract(payload, '$.images') FROM records WHERE stream='steps' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            db.execute("UPDATE records SET stream='discarded-' || stream WHERE stream IN "
                       "('steps','milestones','checkpoints','balance') AND "
                       "COALESCE(json_extract(payload,'$.step'),json_extract(payload,'$.after_step')) > ?",
                       (step,))
        self._publish(self.files.valid)
        self.store.append("checkpoints", dict(self.files.valid, images=cursor))
        self.store.append("recovery", dict(action="resume", step=step, cursor=cursor, skipped=skipped,
                                          previous_cursor=latest[0] if latest else cursor,
                                          sha256=self.files.valid["sha256"]))
        return saved
