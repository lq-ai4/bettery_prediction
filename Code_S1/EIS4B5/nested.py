from pathlib import Path
import os,sys,hashlib,time,warnings
for var in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[var]='1'
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold,LeaveOneGroupOut
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF,WhiteKernel,Matern
from joblib import Parallel,delayed
P=Path(__file__).resolve().parent;os.chdir(P)
v=Path(__file__).resolve().parent.parent
d=pd.read_csv(v/'eis_model_optimization/stage4A_zhang/state_I_enhanced_features.csv',low_memory=False)
cap=pd.read_csv(v/'results/zhang2020/capacity_long.csv').sort_values(['cell_id','cycle_number'])
cap['soh']=cap.discharge_capacity_mAh/cap.groupby('cell_id').discharge_capacity_mAh.transform('first')
cap.to_csv('capacity.csv',index=False) if __name__=='__main__' else None
raw=d.filter(regex='^(stat_|nyq_|band_)').columns.tolist();delta=d.filter(regex='^delta_').columns.tolist()
assert len(raw)==len(delta)==96
X=d[raw+delta].values;y=d.SOH_calculated.values;cells=d.cell_id.values;ids=d.spectrum_id.values
assert d.spectrum_id.is_unique and np.allclose(cap.set_index(['cell_id','cycle_number']).soh.loc[list(zip(cells,d.capacity_cycle))],y,atol=1e-10,rtol=0)
scenarios='T00 T20 T40 T50 T60 T80 D2 C20 C40 C50 C60'.split()
def subset(tag):
 if tag=='D2':return cells!='25C05'
 cut=cap[cap.soh<float(tag[1:])/100].groupby('cell_id').cycle_number.min()
 if tag[0]=='C':cut=cut[cut.index=='25C05']
 return (d.capacity_cycle<d.cell_id.map(cut).fillna(np.inf)).values
def sample(a):
 if len(a)<=1500:return a
 z=np.unique(cells[a]);n=1500//len(z);rng=np.random.default_rng(42)
 return np.concatenate([q if len(q)<=n else rng.choice(q,n,replace=False) for c in z for q in [a[cells[a]==c]]])
sha=lambda b:hashlib.sha256(b).hexdigest()
base=sha(Path(__file__).read_bytes()+X.tobytes()+y.tobytes()+';'.join(ids).encode())
def plan():
 jobs={};rows=[]
 for tag in scenarios:
  a=np.where(subset(tag))[0]
  for tr,te in LeaveOneGroupOut().split(a,groups=cells[a]):
   tr,te=a[tr],a[te];c=cells[te[0]]
   folds=[(tr,te)]+[(tr[i],tr[j]) for i,j in GroupKFold(3).split(tr,groups=cells[tr])]
   for i,(u,w) in enumerate(folds):
    sel=sample(u);key=sha(base.encode()+u.tobytes()+sel.tobytes())[:24]
    if key not in jobs:jobs[key]=(u,sel,set())
    jobs[key][2].update(w.tolist())
    rows.append([tag,c,i,key,len(u),len(sel),len(w),';'.join(ids[u]),';'.join(ids[sel]),';'.join(ids[w])])
 return jobs,pd.DataFrame(rows,columns='tag cell fold key n_pre n_fit n_eval preprocessing_ids fit_ids eval_ids'.split())
def fit(key,u,sel,w,kind,X,y):
 dest=Path('cache')/(key+'_'+kind+'.npz');w=np.array(sorted(w))
 if dest.exists():
  with np.load(dest) as saved:
   if np.array_equal(saved['w'],w):return
 from threadpoolctl import threadpool_limits
 tick=time.time()
 cols=192 if kind=='delta' else 96
 imp=SimpleImputer(strategy='median');a=imp.fit_transform(X[u,:cols]);b=imp.transform(X[w,:cols])
 sc=StandardScaler().fit(a);a=sc.transform(a);b=sc.transform(b)
 if kind=='mat':
  pca=PCA(n_components=16,random_state=42).fit(a);a=pca.transform(a);b=pca.transform(b)
 a=a[np.searchsorted(u,sel)]
 models={}
 if kind in ('mat','rbf'):
  kernel=ConstantKernel(1.)*(Matern(1.,nu=1.5) if kind=='mat' else RBF(1.))+WhiteKernel(1.)
  models['GPR_'+kind]=GaussianProcessRegressor(kernel=kernel,normalize_y=True,random_state=42,n_restarts_optimizer=0)
 else:
  from lightgbm import LGBMRegressor
  from xgboost import XGBRegressor
  kw=dict(n_estimators=300,learning_rate=.05,random_state=42,n_jobs=1)
  models['XGB_'+kind]=XGBRegressor(**kw,max_depth=3,subsample=.8,colsample_bytree=.8,objective='reg:squarederror',verbosity=0)
  models['LGB_'+kind]=LGBMRegressor(**kw,num_leaves=7,max_depth=4,min_child_samples=5,verbosity=-1)
 result={}
 with warnings.catch_warnings(record=True) as log,threadpool_limits(limits=1,user_api='blas'):
  for name,m in models.items():
   m.fit(a,y[sel]);result[name]=m.predict(b)
   if kind in ('mat','rbf'):result['theta']=m.kernel_.theta
 tmp=dest.with_suffix('.tmp.npz');np.savez(tmp,w=w,start=tick,seconds=time.time()-tick,warning=' | '.join(str(t.message) for t in log),**result);tmp.replace(dest)
 print(key,kind,len(sel),round(time.time()-tick,2),flush=True)
if __name__=='__main__':
 Path('cache').mkdir(exist_ok=True)
 jobs,r=plan();print(len(jobs),len(r),flush=True)
 if sys.argv[1]=='gpr':
  r.to_csv('splits.csv',index=False);d[['cell_id','spectrum_id','capacity_cycle','SOH_calculated']].to_csv('samples.csv',index=False)
  Parallel(n_jobs=int(os.getenv('EIS_JOBS','7')),temp_folder=os.getenv('TEMP'),max_nbytes='1M',batch_size=1)(delayed(fit)(k,*a,kind,X,y) for k,a in jobs.items() for kind in ('mat','rbf'))
 else:
  Parallel(n_jobs=3,temp_folder=os.getenv('TEMP'))(delayed(fit)(k,*a,kind,X,y) for k,a in jobs.items() for kind in ['raw','delta'])

