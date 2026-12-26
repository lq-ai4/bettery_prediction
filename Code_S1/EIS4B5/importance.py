"""Within-held-cell grouped permutation of the fixed LightGBM 192-column candidate."""
import nested as n
import numpy as np,pandas as pd
from lightgbm import LGBMRegressor
cols=n.raw+n.delta
assert set(n.delta)=={'delta_'+k for k in n.raw}
blocks={'all_original':n.raw,'all_delta':n.delta}
for name in ['stat','nyq','band']:
 for prefix in ['','delta_']:
  blocks[prefix+name]=[k for k in cols if k.startswith(prefix+name+'_')]
 blocks['paired_'+name]=blocks[name]+blocks['delta_'+name]
for b in ['high','medium','low','very_low']:
 blocks['paired_band_'+b]=[k for k in cols if k.removeprefix('delta_').startswith('band_'+b+'_')]
assert all(blocks.values())
o=pd.read_csv('oof.csv',float_precision='round_trip').query("tag=='T00'").set_index('spectrum_id')
jobs,folds=n.plan();records=[];valid=[]
for row in folds.query("tag=='T00' and fold==0").itertuples():
 u,sel,_=jobs[row.key];w=np.flatnonzero(n.cells==row.cell)
 im=n.SimpleImputer(strategy='median');a=im.fit_transform(n.X[u]);sc=n.StandardScaler().fit(a)
 a=sc.transform(a)[np.searchsorted(u,sel)];x=sc.transform(im.transform(n.X[w]))
 assert x.shape[1]==192
 reg=LGBMRegressor(n_estimators=300,learning_rate=.05,random_state=42,n_jobs=1,num_leaves=7,max_depth=4,min_child_samples=5,verbosity=-1).fit(a,n.y[sel])
 predict=lambda x:reg.booster_.predict(x,num_threads=1)
 p=predict(x);diff=abs(p-o.loc[n.ids[w],'LGB_delta'].values).max();assert diff<1e-8
 base=np.mean(abs(n.y[w]-p));valid.append([row.cell,len(w),base,diff])
 rng=np.random.default_rng(42+int(row.Index));perms=[rng.permutation(len(w)) for _ in range(20)]
 for kind,items,count in [('block',blocks,20),('feature',{k:[k] for k in cols},5)]:
  for name,keys in items.items():
   idx=[cols.index(k) for k in keys]
   batch=np.tile(x,(count,1))
   batch[:,idx]=x[np.concatenate(perms[:count])][:,idx]
   errors=abs(predict(batch).reshape(count,-1)-n.y[w]).mean(axis=1)
   for j,val in enumerate(errors):records.append([kind,name,row.cell,len(w),j,base,val,val-base])
 print(row.cell,base,diff,flush=True)
pd.DataFrame(valid,columns='cell n MAE max_difference'.split()).to_csv('importance_replay.csv',index=False)
d=pd.DataFrame(records,columns='kind feature cell n repeat baseline permuted increase'.split())
d.to_csv('importance_runs.csv',index=False)
q=d.groupby(['kind','feature','cell','n']).increase.mean().reset_index()
q.to_csv('importance_cell.csv',index=False)
summary=[]
for (k,name),z in q.groupby(['kind','feature']):
 a=z.increase.values;w=z.n.values
 rng=np.random.default_rng(42);ix=rng.integers(0,len(a),size=(5000,len(a)))
 boot=np.average(a[ix],weights=w[ix],axis=1)
 summary.append([k,name,np.average(a,weights=w),np.mean(a),np.median(a),sum(a>0),*np.quantile(boot,[.025,.975])])
pd.DataFrame(summary,columns='kind feature pooled cell_mean cell_median positive_cells lower upper'.split()).sort_values(['kind','pooled'],ascending=[True,False]).to_csv('importance.csv',index=False)
