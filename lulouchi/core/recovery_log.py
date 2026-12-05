"""A content-addressed step journal and a rebuildable SQLite view of the accepted updates."""
from contextlib import closing
import hashlib
import json
import sqlite3
import time

from .checkpoint import atomic_write


def event(folder, action, **details):
    with (folder/"adaptive-events.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(at=time.time(),action=action,**details), allow_nan=False)+"\n")


def save_block(folder, previous, rows):
    if not rows:
        return previous
    content = json.dumps(dict(parent=previous, rows=rows), allow_nan=False, separators=(",",":")).encode()
    key = hashlib.sha256(content).hexdigest()
    directory = folder/"step-blocks"
    directory.mkdir(exist_ok=True)
    path = directory/(key+".json")
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != key:
        atomic_write(path,lambda f:f.write(content),"wb")
    return key


def read_block(folder,key):
    if len(key)!=64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid step journal block id")
    data = (folder/"step-blocks"/(key+".json")).read_bytes()
    if hashlib.sha256(data).hexdigest()!=key:
        raise ValueError("Step journal block failed its checksum")
    return json.loads(data)


def write_rows(db, source, rows):
    db.executemany("INSERT OR REPLACE INTO steps VALUES(?,?,?)",
                   ((r["step"],source,json.dumps(r,allow_nan=False)) for r in rows))


def recover_block(folder, db, key, last_step):
    """Recover a missing/corrupt block from the independently stored, keyed step view."""
    try:
        return read_block(folder,key)
    except (FileNotFoundError, ValueError) as exc:
        results = db.execute("SELECT step,record FROM steps WHERE generation=? ORDER BY step",(key,)).fetchall()
        if not results or results[-1][0] != last_step:
            raise ValueError("Step block unavailable in both the journal and its view") from exc
        previous_step = results[0][0] - 1
        previous = db.execute("SELECT generation FROM steps WHERE step=?",(previous_step,)).fetchone()
        if previous_step and previous is None:
            raise ValueError("Missing parent for the damaged step block") from exc
        parent = previous[0] if previous else None
        rows = [json.loads(row[1]) for row in results]
        content = json.dumps(dict(parent=parent,rows=rows),allow_nan=False,separators=(",",":")).encode()
        if hashlib.sha256(content).hexdigest() != key:
            raise ValueError("Step view cannot reproduce the committed block digest") from exc
        directory = folder/"step-blocks"
        directory.mkdir(exist_ok=True)
        atomic_write(directory/(key+".json"),lambda f:f.write(content),"wb")
        event(folder,"journal_block_repaired",block=key,last_step=last_step)
        return dict(parent=parent,rows=rows)


def reconcile(folder, db, generation, head):
    step, cursor = generation["step"],generation["cursor"]
    if not head:
        count = db.execute("SELECT count(*) FROM steps").fetchone()[0]
        if count != step:
            raise ValueError("Incomplete historical step journal; model checkpoint retained")
        return
    repaired = 0
    while head:
        block = recover_block(folder,db,head,step)
        rows = block["rows"]
        if not rows:
            raise ValueError("Empty step journal block")
        for row in reversed(rows):
            if (row["step"] != step or row["stop"] != cursor or
                    row["first"]+row["effective_batch"] != cursor or not 0 <= row["first"] < cursor):
                raise ValueError("Discontinuous canonical sample journal")
            step -= 1
            cursor = row["first"]
        stored = db.execute("SELECT generation,record FROM steps WHERE step BETWEEN ? AND ? ORDER BY step",
                            (rows[0]["step"],rows[-1]["step"])).fetchall()
        try:
            match = len(stored)==len(rows) and all(key==head and json.loads(data)==r
                                                  for (key,data),r in zip(stored,rows))
        except (TypeError, ValueError):
            match = False
        if not match:
            write_rows(db,head,rows)
            repaired += 1
        head = block["parent"]
    if step or cursor:
        raise ValueError("Incomplete canonical sample journal")
    if repaired:
        event(folder,"journal_rebuilt",step=generation["step"],cursor=generation["cursor"],blocks=repaired)


def _publish(folder, generation, rows, head, resume):
    with closing(sqlite3.connect(folder/"adaptive-steps.sqlite3",timeout=10)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS steps (step INTEGER PRIMARY KEY, generation TEXT, record TEXT)")
        db.execute("DELETE FROM steps WHERE step>?",(generation["step"],))
        if resume and head:
            reconcile(folder,db,generation,head)
        else:
            write_rows(db,head or generation["sha256"],rows)
            if resume:
                reconcile(folder,db,generation,head)


def publish_steps(folder, generation, rows, head=None, *, resume=False):
    try:
        _publish(folder,generation,rows,head,resume)
    except sqlite3.DatabaseError as exc:
        # A busy/read-only/full volume is an operational fault, not evidence of corrupt contents.
        if (not resume or not head or not any(hint in str(exc).lower() for hint in
                                               ("not a database","database disk image is malformed"))):
            raise
        database = folder/"adaptive-steps.sqlite3"
        quarantine = folder/f"damaged-steps-{time.time_ns()}.sqlite3"
        database.rename(quarantine)
        for extension in ("-wal","-shm","-journal"):
            sidecar = database.with_name(database.name+extension)
            if sidecar.exists():
                sidecar.rename(quarantine.with_name(quarantine.name+extension))
        event(folder,"journal_view_quarantined",file=quarantine.name)
        _publish(folder,generation,rows,head,resume)
