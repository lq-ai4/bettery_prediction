from pathlib import Path
from pipeline import root,raw
import hashlib,csv,tarfile
def digest(h):
 a=hashlib.sha256()
 for chunk in iter(lambda:h.read(4*1024*1024),b''):a.update(chunk)
 return a.hexdigest()
def one(p):
 with p.open('rb') as h:return digest(h)
def main():
 paths=[p for p in (raw/'Stanford').rglob('*') if p.is_file()]+[raw/s for s in ['Zhang2020/Capacity data.zip','Zhang2020/EIS data.zip','Denso/data.csv','NiriWarwick/DIB_Data.zip','KIT_228_cell/10.35097-1969.tar']]
 with (root/'raw_manifest.csv').open('w',newline='',encoding='utf8') as fh:
  w=csv.writer(fh);w.writerow(['source','bytes','sha256'])
  for p in sorted(paths):
   w.writerow([p.relative_to(raw).as_posix(),p.stat().st_size,one(p)])
  tar=paths[-1]
  with tarfile.open(tar) as t:
   for name in ['cell_eisv2.zip','cell_eocv2.zip']:
    m,=[x for x in t if x.name.endswith(name)]
    val=digest(t.extractfile(m));local=tar.parent/'_extracted'/name
    if local.exists():assert val==one(local),name
    w.writerow(['KIT_228_cell/10.35097-1969.tar!'+m.name,m.size,val])
 print(len(paths),'inputs, 2 KIT archive members checked')
if __name__=='__main__':main()

