"""Input provenance, including an independent check from the original capacity archive."""
from pathlib import Path
import os,hashlib,zipfile,io
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
home=Path(os.getenv('EIS_HOME',Path.home()))
v=s=Path(__file__).resolve().parent.parent
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
raw=Path(os.environ['EIS_RAW'])/'Zhang2020/Capacity data.zip'
files=[raw,v/'results/zhang2020/capacity_long.csv',v/'processed/combined_eis_features.csv']
for ds in ['stanford','zhang2020']:
 files.extend([v/'processed'/ds/name for name in ['eis_features.csv','eis_clean_long.csv']])
 files.extend([s/(key+ds+'.csv') for key in ['04_training_splits/gpr_subsample_','06_raw_gpr/gpr_raw_','07_engineered_gpr/gpr_engineered_']])
pd.DataFrame([[str(p.name),p.stat().st_size,sha(p)] for p in files],columns=['source','bytes','SHA256']).to_csv(P/'input_hashes.csv',index=False)
cap=pd.read_csv(files[1]);rows=[]
with zipfile.ZipFile(raw) as f:
 for cell,h in cap.groupby('cell_id'):
  b=f.read('Capacity data/Data_Capacity_'+cell+'.txt');j=len(b.split(b'\n',2)[1].split())-1
  q=pd.read_table(io.BytesIO(b),sep=r'\s+',skiprows=1,header=None,usecols=[1,2,j],encoding='latin1')
  x=q[q[2]==0].groupby(1)[j].max()
  diff=(x-h.set_index('cycle_number').discharge_capacity_mAh).abs()
  assert diff.notna().all() and diff.max()<1e-10
  for tau in [0,20,40,50,60,80]:
   y=x/x.loc[0];ex=y[y<tau/100];k=ex.index.min() if len(ex) else np.inf
   rows.append([cell,'T%02d'%tau,len(x),int(k) if np.isfinite(k) else None,int(sum(y.index<k)),float(x.iloc[0]),float(x.iloc[-1]),diff.max()])
pd.DataFrame(rows,columns=['cell_id','threshold','full_count','first_excluded_cycle','retained_cycles','Q0_mAh','Qlast_mAh','max_abs_diff_mAh']).to_csv(P/'crossings.csv',index=False)
print(len(files),'inputs;',len(rows),'cell x threshold checks passed')
