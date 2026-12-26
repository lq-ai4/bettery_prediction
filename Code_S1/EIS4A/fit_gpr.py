"""Run in this directory. Data locations can be changed with EIS_HOME."""
from pathlib import Path
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd,hashlib,time,warnings
from joblib import Parallel,delayed
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF,ConstantKernel,WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
home=Path(os.getenv('EIS_HOME',Path.home()))
v=s=Path(__file__).resolve().parent.parent
root=Path(__file__).resolve().parent
out=root/'gpr';out.mkdir(exist_ok=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def train(x,y,tr,te,tag,config):
 path=out/(tag+'.npz')
 key=sha(config.encode()+tr.tobytes()+te.tobytes())
 if path.exists() and str(np.load(path)['key'])==key:return
 start=time.time()
 with warnings.catch_warnings(record=True) as ws:
  imp=SimpleImputer(strategy='median');a=imp.fit_transform(x[tr]);b=imp.transform(x[te])
  sc=StandardScaler().fit(a)
  gp=GaussianProcessRegressor(kernel=ConstantKernel(1.)*RBF(1.)+WhiteKernel(1.),normalize_y=True,random_state=42,n_restarts_optimizer=0)
  gp.fit(sc.transform(a),y[tr]);pred=gp.predict(sc.transform(b))
 tmp=path.with_suffix('.tmp.npz')
 np.savez(tmp,key=key,pred=pred,theta=gp.kernel_.theta,elapsed=time.time()-start,start=start,warn=' | '.join(str(w.message) for w in ws))
 tmp.replace(path)
 print(tag,round(time.time()-start,2),flush=True)
def main():
 cap=pd.read_csv(v/'results/zhang2020/capacity_long.csv').sort_values(['cell_id','cycle_number'])
 cap['soh']=cap.discharge_capacity_mAh/cap.groupby('cell_id').discharge_capacity_mAh.transform('first')
 manifests=[];output=[];logs=[]
 for ds in ['zhang2020','stanford']:
  def read(f,**kw):return pd.read_csv(v/'processed'/ds/(f+'.csv'),low_memory=False,**kw)
  df=read('eis_features').dropna(subset=['SOH_calculated']).reset_index(drop=True)
  ids=df.spectrum_id;assert ids.is_unique
  l=read('eis_clean_long',usecols=['spectrum_id','frequency','Z_re','Z_im'])
  l=l[l.spectrum_id.isin(ids)]
  grid=np.sort(l.frequency.unique())[::-1];common=l.groupby('frequency').size().reindex(grid).values==len(df)
  assert common.sum()==(57 if ds=='zhang2020' else 20)
  pd.DataFrame({'Hz':grid,'common':common}).to_csv(out/(ds+'_grid.csv'),index=False)
  xx=[l.pivot(index='spectrum_id',columns='frequency',values=c).loc[ids,grid].values for c in ['Z_re','Z_im']]
  X={'M1':np.stack(xx,axis=2).reshape(len(df),-1),'M1a':np.hstack([a[:,common] for a in xx]),'M2':df.filter(regex='^(stat_|nyq_|band_)').values}
  assert X['M2'].shape[1]==96 and np.isfinite(X['M1a']).all()
  y=df.SOH_calculated.values;g=df.cell_id.values
  if ds=='zhang2020':
   df['capacity_cycle']=ids.str.extract(r'_c(\d+)$')[0].astype(int)-1
   labels=cap.set_index(['cell_id','cycle_number']).soh
   assert np.allclose(y,labels.loc[list(zip(g,df.capacity_cycle))],atol=1e-12,rtol=0)
  else:df['capacity_cycle']=-1
  old=pd.read_csv(s/'04_training_splits'/('gpr_subsample_'+ds+'.csv')).set_index('test_cell')
  configs={k:sha(Path(__file__).read_bytes()+a.tobytes()+y.tobytes()+';'.join(ids).encode()) for k,a in X.items()}
  jobs=[];meta=[]
  for tau in ([0,20,40,50,60,80] if ds=='zhang2020' else [0]):
   cut=cap[cap.soh<tau/100].groupby('cell_id').cycle_number.min()
   keep=(df.capacity_cycle<df.cell_id.map(cut).fillna(np.inf)).values
   rng=np.random.default_rng(42)
   for c in np.unique(g):
    te=np.where(keep&(g==c))[0];full=np.where(keep&(g!=c))[0]
    tr=full
    if len(full)>1500:
     cs=np.unique(g[full]);n=1500//len(cs)
     tr=np.concatenate([a if len(a)<=n else rng.choice(a,n,replace=False) for j in cs for a in [full[g[full]==j]]])
    if not tau:assert list(ids.iloc[tr])==old.loc[c].sampled_spectrum_ids.split(';')
    label=f'T{tau:02d}';tag=ds+'_'+label+'_'+c
    manifests.append([ds,label,c,len(full),len(tr),';'.join(ids.iloc[tr]),';'.join(ids.iloc[te])])
    h=df.iloc[te][['cell_id','spectrum_id','capacity_cycle']].assign(dataset=ds,threshold=label,y_true=y[te],M0=y[full].mean())
    models=['M1a'] if not tau else ['M1','M2']
    if not tau:
     for k,sub in [('M1','06_raw_gpr/gpr_raw_'),('M2','07_engineered_gpr/gpr_engineered_')]:
      r=pd.read_csv(s/(sub+ds+'.csv')).set_index('spectrum_id').loc[ids.iloc[te]]
      assert np.allclose(r.y_true,y[te]);h[k]=r.y_pred.values
    meta.append((h,tag,models))
    for k in models:jobs.append(delayed(train)(X[k],y,tr,te,tag+'_'+k,configs[k]))
  pd.DataFrame(manifests,columns=['dataset','threshold','test_cell','n_before','n_after','train_ids','test_ids']).to_csv(root/'gpr_splits.csv',index=False)
  Parallel(n_jobs=int(os.getenv('EIS_JOBS','5')),max_nbytes='1M',temp_folder=os.getenv('TEMP'))(jobs)
  for h,tag,models in meta:
   for k in models:
    data=np.load(out/(tag+'_'+k+'.npz'));h[k]=data['pred']
    logs.append([tag,k,str(data['key']),float(data['start']),float(data['elapsed']),str(data['theta']),str(data['warn'])])
   output.append(h)
  pd.concat(output).to_csv(root/'gpr_oof.csv',index=False)
  pd.DataFrame(logs,columns=['fold','model','hash','start_epoch','seconds','theta','warning']).to_csv(root/'gpr_log.csv',index=False)
if __name__=='__main__':main()

