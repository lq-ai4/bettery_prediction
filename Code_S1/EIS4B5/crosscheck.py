import sys,os
from pathlib import Path
import numpy as np,pandas as pd
from detector import detect
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'01_source_code'))
import zhang2020_knee as zk
log=[]
def compare(c,x,y,model):
 r=zk.detect_knee(c,x,y);p,code,conf,bw,*_=detect(x,y)[0]
 new={'ok':'KNEE_DETECTED','disagree':'AMBIGUOUS_KNEE','multiple':'AMBIGUOUS_KNEE','short':'INSUFFICIENT_DATA'}.get(code,'NO_KNEE_DETECTED')
 ok=np.isclose(r['knee_cycle'],p,equal_nan=True,atol=1e-8,rtol=0) and new==r['knee_status'] and (not np.isfinite(p) or conf==r['knee_reliability'])
 log.append([model,c,len(x),p,r['knee_cycle'],new,r['knee_status'],conf,r['knee_reliability'],ok])
for c,z in pd.read_csv('capacity.csv',float_precision='round_trip').groupby('cell_id'):
 compare(c,z.cycle_number.values,z.soh.values,'capacity')
if Path('oof.csv').exists():
 for c,z in pd.read_csv('oof.csv',float_precision='round_trip').query("tag=='T00'").groupby('cell_id'):
  z=z.sort_values('capacity_cycle')
  for m in ['GPR','XGB','LGB']:compare(c,z.capacity_cycle.values,z[m].values,m)
t=pd.DataFrame(log,columns='model cell n new old status old_status conf old_conf pass_test'.split())
t.to_csv('crosscheck.csv',index=False);print(t[~t.pass_test]);print(t.pass_test.sum(),len(t));assert t.pass_test.all()
