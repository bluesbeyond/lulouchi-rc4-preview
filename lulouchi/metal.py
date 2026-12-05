"""Read new Metal command-buffer diagnostics from job-owned logs."""

def metal_failures(paths):
    offsets={p:p.stat().st_size if p.exists() else 0 for p in paths}
    def failed():
        for path in paths:
            if not path.exists() or path.stat().st_size==offsets[path]:
                continue
            with path.open('rb') as f:
                f.seek(offsets[path])
                chunk=f.read()
                offsets[path]=f.tell()
            if any(error in chunk.lower() for error in (b'command buffer exited with error',
                   b'impacting interactivity', b'metal command buffer failed')):
                return path.name
    return failed
