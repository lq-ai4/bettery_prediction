"""Run from EIS_Lit. Supply EIS_HOME with the project input directories."""
import os,hashlib
from pathlib import Path
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import pandas as pd,numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF,WhiteKernel
from sklearn.metrics import r2_score
h=Path(os.getenv('EIS_HOME',Path.home()))
v=Path(__file__).resolve().parent.parent/'processed'
files=[];scores=[];summary=[]
def read(f):
 files.append([f.name,hashlib.sha256(f.read_bytes()).hexdigest()])
 return pd.read_csv(f,low_memory=False)
for ds in ['denso','zhang2020']:
 d=read(v/ds/'eis_features.csv')
 z=read(v/ds/'eis_clean_long.csv')
 if ds=='denso':
  a=read(Path(os.environ['EIS_RAW'])/'Denso/data.csv')
  a.index=[f'd{c:02d}_e{i:04d}' for i,c in enumerate(a.seriesIdx)]
  assert set(a.index)==set(d.spectrum_id)
  a=a.loc[d.spectrum_id]
  assert set(a[a.isTest==1].seriesIdx)=={7,10,13,17,24,30,31}
  assert np.allclose(a.q,d.SOH_official) and np.array_equal(a.seriesIdx,d.cell_id.str[1:].astype(int))
  te=a.isTest.values==1;y=a.q.values
 else:
  d=d[d.cell_id.str.startswith('25C') & d.spectrum_id.str.contains('_stateV_')].dropna(subset=['SOH_calculated'])
  assert set(d.cell_id)=={f'25C0{i}' for i in range(1,9)}
  te=d.cell_id.str[-1].astype(int).values>4;y=d.SOH_calculated.values
 assert not set(d.cell_id[te])&set(d.cell_id[~te])
 z=z[z.spectrum_id.isin(d.spectrum_id)]
 raw=z.pivot(index='spectrum_id',columns='frequency',values=['Z_re','Z_im']).loc[d.spectrum_id]
 raw=raw.reindex(columns=[(c,f) for f in sorted(z.frequency.unique(),reverse=True) for c in ['Z_re','Z_im']])
 eng=d.filter(regex='^(stat_|nyq_|band_)')
 assert eng.shape[1]==96 and raw.shape[1]==(138 if ds=='denso' else 120) and np.isfinite(y).all()
 out=d[['spectrum_id','cell_id']].copy();out['test']=te;out['y']=y
 print(ds,len(y),sum(te))
 for name,X in [('mean',None),('raw',raw.values),('features',eng.values),('raw_sqrt',raw.values),('features_sqrt',eng.values)]:
  if X is None:p=np.repeat(y[~te].mean(),sum(te))
  else:
   m=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),GaussianProcessRegressor(kernel=ConstantKernel(1.)*RBF(np.sqrt(X.shape[1]) if name.endswith('_sqrt') else 1.)+WhiteKernel(1.),normalize_y=True,n_restarts_optimizer=0,random_state=42))
   p=m.fit(X[~te],y[~te]).predict(X[te])
  if X is not None:print(ds,name,m[-1].kernel_,m[-1].log_marginal_likelihood_value_)
  out.loc[te,name]=p
  for c,g in [('pooled',out[te]),*out[te].groupby('cell_id')]:
   err=g[name]-g.y
   scores.append([ds,name,c,len(g),abs(err).mean(),np.sqrt(np.mean(err**2)),r2_score(g.y,g[name]),abs(err).max()])
 out.to_csv(ds+'_predictions.csv',index=False)
 g=out[te];loss=abs(g.raw-g.y)-abs(g.features-g.y);z=loss.groupby(g.cell_id).agg(['mean','size'])
 b=np.random.default_rng(42).integers(0,len(z),(5000,len(z)))
 vals=np.average(z['mean'].values[b],weights=z['size'].values[b],axis=1)
 summary.append([ds,len(z),sum(z['mean']>0),loss.mean(),*np.quantile(vals,[.025,.975])])
m=pd.DataFrame(scores,columns='data model cell n MAE RMSE R2 maxAE'.split())
m.to_csv('metrics.csv',index=False);print(m[m.cell.isin(['pooled','25C05'])].round(6))
q=pd.DataFrame(summary,columns='data cells improved reduction lower upper'.split());q.to_csv('paired.csv',index=False);print(q)
pd.DataFrame(files,columns=['file','sha256']).to_csv('inputs.csv',index=False)

