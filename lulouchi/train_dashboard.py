"""Read-only training and resource views backed by the selected job's artifacts."""
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .monitoring import replay


def read(path, default=None):
    try: return json.loads(path.read_text())
    except (OSError, ValueError): return default


def snapshot(root, port):
    cases=[]
    state=read(root/'state.json',{})
    paired=read(root/'comparison.json',[])
    if paired:
        experiments=[(root/entry['directory'],entry['id'],entry['name']) for entry in paired]
    else:
        experiments=[(root,None,None)]
    for directory, run_id, label in experiments:
        run_state=read(directory/'state.json',{})
        for case in read(directory/'experiment.json',{}).get('cases',[]):
            cell=directory/case['id']
            phase=run_state.get('phase')
            trial=run_state.get('local_batch')
            if phase=='calibration' and isinstance(trial,int):
                current=directory/'calibration'/str(trial)/case['id']
            else:
                current=cell
            pick=read(current/'selection.json',{}).get('selected',{})
            hosts=read(current/'setup.json',{}).get('settings',{}).get('hosts',[])
            cases.append(dict(id=run_id or case['id'],name=label or case['name'],phase=phase,hosts=hosts,
                              selection={k:pick[k] for k in ('shards','micro','images_s','combined_used_fraction') if k in pick},
                              timing=read(directory/'timing.json',{}),
                              progress=read(current/'progress.json',{}),deciles=read(cell/'deciles.json',[]),
                              result=read(cell/'result.json',{})))
    if paired and cases:
        active=next((c for c in cases if c['phase']!='complete'),cases[-1])
        state=dict(case=active['id'],phase=active['phase'],name=active['name'])
    archive = replay.snapshot(root)
    resources = {k: archive[k] for k in ('nodes','summary','sampled_at')}
    return dict(queue=read(root/'queue.json',{}),state=state,cases=cases,
                resources=resources,error=read(root/'error.json',{}),now=time.time())


def serve(root,port,resource_port,mode="auto"):
    root=Path(root).expanduser().resolve()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=urlsplit(self.path).path
            fixed=(root/'config.json').is_file() and (root/'inventory').is_dir() and (root/'plans').is_dir()
            managed=(root/'session.json').is_file() or (root/'training.sqlite3').is_file()
            adaptive=(root/'adaptive-identity.json').is_file()
            if path in ('/resources', '/api/resources') or (path == '/' and (
                    mode in ('live', 'replay') or (root / 'resources.sqlite3').is_file())):
                try:
                    media, body = replay.response(root, path[1:] or "resources", self.path, mode)
                except ValueError as exc:
                    return self.send_error(400, str(exc))
            elif path in ('/', '/training'):
                media='text/html; charset=utf-8'
                if managed or fixed or adaptive or any((root/f).exists() for f in ('state.json','experiment.json','comparison.json','queue.json')):
                    page='managed_dashboard.html' if managed or adaptive else 'fixed_dashboard.html' if fixed else 'train_dashboard.html'
                    body=Path(__file__).with_name(page).read_bytes()
                else:
                    body='<meta charset="utf-8"><meta http-equiv="refresh" content="2"><p>Waiting for the job configuration…</p>'.encode()
            elif path=='/api/training':
                if adaptive:
                    from .monitoring.adaptive import view
                    data=dict(view(root),resource_url="resources")
                elif managed:
                    from .monitoring.training import view
                    data=dict(view(root),resource_url="resources")
                elif fixed:
                    from .fixed_dashboard import snapshot as fixed_snapshot
                    data=fixed_snapshot(root)
                else:
                    data=snapshot(root,resource_port)
                media,body='application/json',json.dumps(data,allow_nan=False).encode()
            else: return self.send_error(404)
            self.send_response(200); self.send_header('Content-Type',media)
            self.send_header('Cache-Control','no-store'); self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            try: self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError): pass
        def log_message(self,*args): pass
    with ThreadingHTTPServer(('127.0.0.1',port),Handler) as server: server.serve_forever()
