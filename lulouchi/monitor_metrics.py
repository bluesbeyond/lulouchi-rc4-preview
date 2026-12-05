"""Record and summarize readings from the shared Lulouchi resource dashboard."""
import http.client
import json
import statistics
import threading
import time
from contextlib import contextmanager


@contextmanager
def system_samples(port, filename):
    stop = threading.Event()
    def sample():
        with filename.open('a', buffering=1) as f:
            while not stop.is_set():
                conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
                try:
                    conn.request('GET', '/api/resources')
                    data = json.load(conn.getresponse())
                    row = {k: data[k] for k in ('sampled_at', 'nodes')}
                except (ValueError, KeyError, OSError, http.client.HTTPException) as exc:
                    row = {'error': str(exc)}
                finally:
                    conn.close()
                f.write(json.dumps(dict(read_at=time.time(), **row)) + '\n')
                stop.wait(5)
    thread = threading.Thread(target=sample, daemon=True)
    if port:
        thread.start()
    try:
        yield
    finally:
        stop.set()
        if port:
            thread.join()


def summarize_resources(path, names, start, end):
    """Summarize distinct, online monitor readings during the timed request."""
    keys = ('cpu_pct', 'gpu_pct', 'cpu_watts', 'gpu_watts', 'ane_watts', 'cpu_temp_c',
            'gpu_temp_c', 'memory_available', 'gpu_memory', 'gpu_freq_mhz', 'gpu_idle_ratio',
            'combined_watts', 'rx_bps', 'tx_bps')
    series = {host: {key: [] for key in keys} for host in names}
    seen = set()
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            stamp = row.get('sampled_at', 0)
            if not start <= stamp <= end:
                continue
            for node in row.get('nodes', []):
                host = node.get('host')
                if host not in series or not node.get('online'):
                    continue
                for key in keys:
                    value = node.get(key)
                    tick = node.get('power_sample_at') if key.endswith('_watts') or key in ('gpu_freq_mhz','gpu_idle_ratio') else node.get('last_seen', stamp)
                    if tick is None or not start <= tick <= end or value is None or (host, key, tick) in seen:
                        continue
                    seen.add((host, key, tick))
                    series[host][key].append(value)
    return {host: {key: dict(n=len(values), mean=statistics.mean(values), min=min(values), max=max(values))
                   for key, values in metrics.items() if values} for host, metrics in series.items()}
