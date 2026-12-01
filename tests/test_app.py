import sys,unittest,threading,json,tempfile,zipfile
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import server,install_model
class TestApp(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.http=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler)
  cls.url=f'http://127.0.0.1:{cls.http.server_port}'
  cls.thread=threading.Thread(target=cls.http.serve_forever,daemon=True);cls.thread.start()
 @classmethod
 def tearDownClass(cls):cls.http.shutdown();cls.http.server_close()
 def request(self,data=None,path='/api/predict',origin=None):
  headers={'Content-Type':'application/json'}
  if origin:headers['Origin']=origin
  req=Request(self.url+path,data=None if data is None else json.dumps(data).encode(),headers=headers)
  try:
   with urlopen(req) as r:return r.status,r.read()
  except HTTPError as e:return e.code,e.read()
 def test_home(self):self.assertIn(b'ReviewLens',self.request(path='/')[1])
 def test_missing_model(self):
  with tempfile.TemporaryDirectory() as d,patch.object(server,'MODEL',Path(d)):
   self.assertFalse(json.loads(self.request(path='/api/status')[1])['available'])
   self.assertEqual(self.request({'reviews':[{'review_id':'1','review':'pin tốt'}]})[0],503)
 def test_invalid(self):
  for x in [[],[{}],[{'review_id':'1','review':''}]]:self.assertEqual(self.request({'reviews':x})[0],400)
 def test_origin(self):self.assertEqual(self.request({'reviews':[]},origin='https://example.com')[0],403)
 def test_contract(self):
  result=[{'review_id':'1','review':'pin tốt','aspects':['BATTERY'],'labels':['Positive'],'truncated':False}]
  with patch.object(server,'infer',return_value=result):self.assertEqual(json.loads(self.request({'reviews':[{'review_id':'1','review':'pin tốt'}]})[1])['results'],result)
 def test_no_model_download(self):self.assertEqual(self.request(path='/model/selected.pt')[0],404)
 def test_zip_escape(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'bad.zip'
   with zipfile.ZipFile(p,'w') as z:z.writestr('../escape','bad')
   with self.assertRaises(ValueError):install_model.install(p,Path(d)/'model')
   self.assertFalse((Path(d)/'escape').exists())
if __name__=='__main__':unittest.main()
