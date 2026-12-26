"""Restore historical XGBoost threading before the OpenMP runtime loads."""
import os,time
os.environ.pop('OMP_NUM_THREADS',None)
import numpy as np,pandas as pd
from xgboost import XGBRegressor
import nested as n
from pathlib import Path
jobs,_=n.plan()
root=Path('original');root.mkdir(exist_ok=True)
for key,(u,sel,w) in jobs.items():
 dest=root/(key+'.npz');w=np.array(sorted(w))
 if dest.exists() and np.array_equal(np.load(dest)['w'],w):continue
 tick=time.time();result={}
 for k,N in [('raw',96),('delta',192)]:
  imp=n.SimpleImputer(strategy='median');a=imp.fit_transform(n.X[u,:N]);b=imp.transform(n.X[w,:N]);sc=n.StandardScaler().fit(a)
  a=sc.transform(a)[np.searchsorted(u,sel)];b=sc.transform(b)
  reg=XGBRegressor(n_estimators=300,max_depth=3,learning_rate=.05,subsample=.8,colsample_bytree=.8,objective='reg:squarederror',random_state=42,n_jobs=-1,verbosity=0)
  reg.fit(a,n.y[sel]);result['XGB_'+k]=reg.predict(b)
 tmp=dest.with_suffix('.tmp.npz');np.savez(tmp,w=w,start=tick,seconds=time.time()-tick,**result);tmp.replace(dest)
 print(key,round(time.time()-tick,2),flush=True)
