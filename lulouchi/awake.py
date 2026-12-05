"""Hold a macOS idle-system-sleep assertion only while a training replica is open."""
from contextlib import contextmanager
import os
import subprocess


@contextmanager
def prevent_idle_sleep():
    # -w also releases the assertion if Python is killed before it can clean up.
    with subprocess.Popen(
        ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ) as process:
        try:
            yield
        finally:
            process.terminate()
