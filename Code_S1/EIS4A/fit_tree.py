"""Rebuild 96 features + initial differences in memory. Fit every tree on all other cells."""
from pathlib import Path
import os,time,hashlib
import numpy as np,pandas as pd
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
root=Path(__file__).resolve().parent
v=Path(__file__).resolve().parent.parent
out=root/'trees';out.mkdir(exist_ok=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
d=pd.read_csv(v/'processed/zhang2020/eis_features.csv',low_memory=False)
d=d[d.spectrum_id.str.contains('_stateI_c')].dropna(subset=['SOH_calculated']).copy()
d['capacity_cycle']=d.spectrum_id.str.split('_c').str[-1].astype(int)-1
d=d.sort_values(['cell_id','capacity_cycle']).reset_index(drop=True)
raw=[c for c in d if c.startswith(('stat_','nyq_','band_'))];assert len(raw)==96
x=d[raw].to_numpy(float);diff=x.copy()
for cell in d.cell_id.unique():
 idx=d.index[d.cell_id==cell].to_numpy();diff[idx]=x[idx]-x[idx[0]]
cols=raw+['delta_'+c for c in raw]
d=pd.concat([d,pd.DataFrame(diff,columns=cols[96:])],axis=1)
cap=pd.read_csv(v/'results/zhang2020/capacity_long.csv').sort_values(['cell_id','cycle_number'])
cap['soh']=cap.discharge_capacity_mAh/cap.groupby('cell_id').discharge_capacity_mAh.transform('first')
manifest=[];results=[];start=time.time()
for name in ['T00','D2','C40','C50','C60','T20','T40','T50','T60','T80','C20']:
 cut=cap[cap.soh<int(name[1:])/100].groupby('cell_id').cycle_number.min()
 if name.startswith('C'):cut=cut.loc[['25C05']]
 if name=='D2':cut=pd.Series({'25C05':0})
 a=d[d.capacity_cycle<d.cell_id.map(cut).fillna(np.inf)]
 X=a[cols].to_numpy();y=a.SOH_calculated.to_numpy();g=a.cell_id.to_numpy()
 fold=[]
 for c in np.unique(g):
  tr=np.where(g!=c)[0];te=np.where(g==c)[0]
  h=a.iloc[te][['cell_id','spectrum_id','capacity_cycle']].assign(experiment=name,y_true=y[te])
  trainids=';'.join(a.iloc[tr].spectrum_id);testids=';'.join(h.spectrum_id)
  key=sha(Path(__file__).read_bytes()+X[tr].tobytes()+y[tr].tobytes()+trainids.encode())
  path=out/(key+'.npz')
  reused=path.exists()
  if not reused:
   t=time.time();pred={};timing=[]
   for j,n in enumerate([96,192]):
    imp=SimpleImputer(strategy='median');u=imp.fit_transform(X[tr,:n]);w=imp.transform(X[te,:n])
    for m,reg in [('XGB',XGBRegressor(n_estimators=300,max_depth=3,learning_rate=.05,subsample=.8,colsample_bytree=.8,objective='reg:squarederror',random_state=42,n_jobs=-1,verbosity=0)),('LGBM',LGBMRegressor(n_estimators=300,learning_rate=.05,num_leaves=7,max_depth=4,min_child_samples=5,verbosity=-1,random_state=42,n_jobs=1))]:
     t0=time.time();reg.fit(u,y[tr]);t1=time.time();pred[m+'_B'+str(j+1)]=reg.predict(w);timing.extend([t1-t0,time.time()-t1])
   tmp=path.with_suffix('.tmp.npz');np.savez(tmp,ids=testids,start=t,timing=timing,**pred);tmp.replace(path)
  with np.load(path) as r:
   assert str(r['ids']).split(';')[:len(te)]==testids.split(';')
   for m in ['XGB_B1','XGB_B2','LGBM_B1','LGBM_B2']:h[m]=r[m][:len(te)]
   manifest.append([name,c,len(tr),len(te),key,reused,float(r['start']),*r['timing'],trainids,testids])
  fold.append(h)
 whole=pd.concat(fold);results.append(whole)
 e=whole[['XGB_B1','XGB_B2','LGBM_B1','LGBM_B2']].sub(whole.y_true,axis=0).abs().mean().values
 print(name,len(a),e,(1-e[1::2]/e[::2])*100,time.time()-start,flush=True)
 if name=='T00':assert np.allclose(e,[.0587187832,.045316165,.059663813,.045542636],rtol=0,atol=1e-7)
 pd.concat(results).to_csv(root/'tree_oof.csv',index=False)
 pd.DataFrame(manifest,columns=['experiment','test_cell','n_train','n_test','key','cache','start_epoch']+[m+'_'+t for m in ['XGB_B1','LGBM_B1','XGB_B2','LGBM_B2'] for t in ['fit_s','predict_s']]+['train_ids','test_ids']).to_csv(root/'tree_splits.csv',index=False)
