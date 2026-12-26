import os,sys,subprocess,time,json,hashlib,concurrent.futures as cf
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
raw=Path(os.getenv('EIS_RAW',root/'raw_datasets'))
raw=raw.resolve()
src=root/'01_source_code';logs=root/'logs';logs.mkdir(exist_ok=True)
os.environ.update(PYTHONIOENCODING='utf-8',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
def run(tag,file,*args,cwd=root,env=None):
 cmd=[sys.executable,'-B','-u',str(file),*map(str,args)]
 log=logs/(tag+'.log');done=logs/(tag+'.json')
 info=dict(cmd=cmd,start=time.time(),cwd=str(cwd),source=hashlib.sha256(Path(file).read_bytes()).hexdigest())
 print('START',tag,flush=True)
 with log.open('wb') as h:rc=subprocess.call(cmd,cwd=cwd,env=env,stdout=h,stderr=subprocess.STDOUT)
 info.update(seconds=time.time()-info['start'],exit=rc)
 done.write_text(json.dumps(info))
 print(tag,rc,round(info['seconds']),flush=True)
 if rc:raise RuntimeError(log.read_text(encoding='utf8',errors='replace')[-1200:])
def prep():
 with cf.ThreadPoolExecutor(6) as pool:
  jobs=[pool.submit(run,'prep_'+ds,src/'preprocess.py','--dataset',ds,'--data-root',raw/path,*(['--no-ecm'] if ds in ['zhang2020','kit'] else [])) for ds,path in zip(['zhang2020','stanford','denso','niri','kit'],['Zhang2020','Stanford','Denso','NiriWarwick','KIT_228_cell'])]
  jobs.append(pool.submit(run,'capacity',src/'zhang2020_knee.py','--data-root',raw/'Zhang2020','--output-dir','results/zhang2020'))
  for j in jobs:j.result()
 run('combine',src/'build_combined.py')
if __name__=='__main__':prep()
