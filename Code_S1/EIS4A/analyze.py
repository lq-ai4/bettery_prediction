"""Pooled and cell-macro comparisons. P2 always uses the T00 predictor on matched IDs."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
P=Path(__file__).resolve().parent
def summarize(t,g):
 metrics=[];pairs=[];cells=[];changes=[]
 def measure(ds,cond,mode,h,names,contrasts):
  y=h.y_true; scores={}
  for name in names:
   pred=h[name];mae=mean_absolute_error(y,pred);scores[name]=mae
   metrics.append([ds,cond,mode,name,len(y),h.cell_id.nunique(),mae,np.sqrt(mean_squared_error(y,pred)),r2_score(y,pred),y.mean(),y.std(),y.min(),y.max()])
  for l,r in contrasts:
   e=h[[l,r]].sub(y,axis=0).abs().groupby(h.cell_id).mean()
   diff=e[r]-e[l];n=len(e)
   boot=np.random.default_rng(42).choice(diff.to_numpy(),(10000,n),replace=True).mean(1)
   lo,hi=np.quantile(boot,[.025,.975])
   pairs.append([ds,cond,mode,l,r,scores[l],scores[r],100*(1-scores[r]/scores[l]),n,sum(diff<0),sum(diff>0),sum(diff==0),e[l].mean(),e[r].mean(),diff.mean(),diff.median(),lo,hi])
   for c,row in e.iterrows():cells.append([ds,cond,mode,l,r,c,row[l],row[r],diff[c]])
 def process(ds,table,field,names,contrasts):
  full=table[table[field]=='T00'].set_index('spectrum_id')
  for cond,h in table.groupby(field):
   h=h.set_index('spectrum_id');f=full.loc[h.index]
   assert np.array_equal(h.y_true,f.y_true)
   measure(ds,cond,'P1' if cond=='T00' else 'P3',h,names,contrasts)
   if cond=='T00':
    if 'M1a' in h:measure(ds,cond,'COMMON',h,['M1','M1a','M2'],[('M1','M1a'),('M1a','M2')])
   else:
    measure(ds,cond,'P2',f,names,contrasts)
    joined=h[['cell_id','y_true']].copy()
    for m in names:
     joined[m+'_fixed']=f[m];joined[m+'_refit']=h[m]
     a,b,c=[np.mean(abs(q.y_true-q[m])) for q in [full,f,h]]
     changes.append([ds,cond,m,a,b,c,b-a,c-b])
    measure(ds,cond,'PAIRED',joined,[m+x for m in names for x in ['_fixed','_refit']],[(m+'_fixed',m+'_refit') for m in names])
    if cond.startswith('C'):
     for label,mask in [('25C05',h.cell_id=='25C05'),('others',h.cell_id!='25C05')]:
      for tag,q in [('P2',f),('P3',h)]:measure(ds,cond,tag+'_'+label,q[mask],names,contrasts)
 process('StateI',t,'experiment',['XGB_B1','XGB_B2','LGBM_B1','LGBM_B2'],[('XGB_B1','XGB_B2'),('LGBM_B1','LGBM_B2')])
 for ds,h in g.groupby('dataset'):process(ds,h,'threshold',['M0','M1','M2'],[('M1','M2'),('M0','M1'),('M0','M2')])
 for file,data,cols in [
 ('metrics',metrics,'dataset condition mode model n cells MAE RMSE R2 y_mean y_std y_min y_max'),
 ('comparisons',pairs,'dataset condition mode left right left_MAE right_MAE improvement_pct cells improved worse tied macro_left macro_right mean_delta median_delta ci025 ci975'),
 ('cell_pairs',cells,'dataset condition mode left right cell_id left_MAE right_MAE delta'),
 ('window_effect',changes,'dataset condition model P1 P2 P3 window_delta retrain_delta')]:
  pd.DataFrame(data,columns=cols.split()).to_csv(P/(file+'.csv'),index=False)
if __name__=='__main__':summarize(pd.read_csv(P/'tree_oof.csv'),pd.read_csv(P/'gpr_oof.csv'))
