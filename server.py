"""Local-only ReviewLens server. No training; checkpoint loaded lazily once."""
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse
import argparse, json, threading, logging, mimetypes
import lexical
ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'model'
REQUIRED = ['selected.pt', 'protocol.json', 'frozen_manifest.json', 'tokenizer/tokenizer_config.json', 'encoder_config/config.json']
_predictor = None
_lock = threading.Lock()
def missing():
    return [name for name in REQUIRED if not (MODEL/name).is_file()]
def infer(reviews):
    global _predictor
    if missing():
        raise FileNotFoundError('Chưa có model. Đặt bamibert_v1_model.zip cạnh server.py và chạy install_model.py. Thiếu: '+', '.join(missing()))
    with _lock:
        if _predictor is None:
            from inference import Predictor
            _predictor = Predictor(MODEL, device='cpu')
        results=[]
        for row in reviews:
            result=_predictor.predict(row['review'])
            result.update(review_id=row['review_id'],review=row['review'])
            results.append(result)
        return results
class Handler(BaseHTTPRequestHandler):
    def json_response(self,code,obj):
        body=json.dumps(obj,ensure_ascii=False).encode('utf-8')
        self.send_response(code);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
    def do_GET(self):
        path=urlparse(self.path).path
        if path=='/api/status':return self.json_response(200,{'available':not missing(),'loaded':_predictor is not None,'missing':missing()})
        routes = {'/': 'index.html', '/index.html': 'index.html', '/workbench': 'workbench.html'}
        if path.startswith('/assets/') and path[8:] in ('sb-admin.css','studio.css','studio.js','dev.json'):
            routes[path] = path[1:]
        if path not in routes:
            return self.json_response(404,{'error':'Not found'})
        file = ROOT/'web'/routes[path]
        body=file.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', (mimetypes.guess_type(file.name)[0] or 'application/octet-stream')+'; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        if self.path not in ('/api/predict','/api/predict-cpu'):return self.json_response(404,{'error':'Not found'})
        # Local browser only; reject requests from unrelated websites.
        origin=self.headers.get('Origin')
        if origin and origin not in (f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'):
            return self.json_response(403,{'error':'Origin không được phép'})
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=1000000:raise ValueError('Request quá lớn hoặc rỗng.')
            payload=json.loads(self.rfile.read(size));reviews=payload.get('reviews')
            if not isinstance(reviews,list) or not 1<=len(reviews)<=32:raise ValueError('Mỗi request cần 1–32 bình luận.')
            ids=set()
            for r in reviews:
                if not isinstance(r,dict) or not isinstance(r.get('review'),str) or not r['review'].strip() or len(r['review'])>10000:raise ValueError('Bình luận cần 1–10.000 ký tự.')
                if not isinstance(r.get('review_id'),str) or not r['review_id'] or r['review_id'] in ids:raise ValueError('review_id thiếu hoặc trùng.')
                ids.add(r['review_id'])
            result=([dict(**lexical.predict(r["review"]), **r) for r in reviews]
                    if self.path=="/api/predict-cpu" else infer(reviews))
            self.json_response(200,{'results':result})
        except (ValueError,TypeError,AttributeError) as e:self.json_response(400,{'error':str(e)})
        except FileNotFoundError as e:self.json_response(503,{'error':str(e)})
        except Exception as e:
            logging.exception('Inference failed')
            self.json_response(500,{'error':f'Không nạp/chạy được model: {type(e).__name__}: {e}. Xem cửa sổ PowerShell.'})
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--port',type=int,default=8000);args=ap.parse_args()
    print(f'ReviewLens: http://127.0.0.1:{args.port} | Ctrl+C to stop',flush=True)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
