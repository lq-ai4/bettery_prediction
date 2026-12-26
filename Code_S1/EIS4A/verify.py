"""Read-only checks on the computed predictions, plus fault injection using copies."""
import pandas as pd,numpy as np,os
from pathlib import Path
P=Path(__file__).resolve().parent
v=Path(__file__).resolve().parent.parent
T=['T00','T20','T40','T50','T60','T80']
C=['C20','C40','C50','C60','D2']
def ck(ok,why):
 if not ok:raise ValueError(why)
def close(a,b,why):ck(np.allclose(a,b,rtol=0,atol=1e-10,equal_nan=True),why)
def source():
 f=pd.read_csv(v/'processed/combined_eis_features.csv',usecols=['dataset','spectrum_id','cell_id','target_soh','cycle_number']).dropna(subset=['target_soh'])
 z=f[f.dataset=='zhang2020'].copy();z['cycle']=z.cycle_number-1
 st=f[f.dataset=='stanford'].copy();st['cycle']=-1
 cap=pd.read_csv(v/'results/zhang2020/capacity_long.csv').sort_values(['cell_id','cycle_number'])
 cap['soh']=cap.discharge_capacity_mAh/cap.groupby('cell_id').discharge_capacity_mAh.transform('first')
 x=z.merge(cap,left_on=['cell_id','cycle'],right_on=['cell_id','cycle_number'],validate='m:1')
 ck(len(x)==len(z),'unmatched cycles');close(x.target_soh,x.soh,'capacity labels')
 src={('stanford','T00'):st.set_index('spectrum_id')}
 for cond in T+C:
  u=z.copy()
  if cond=='D2':u=u[u.cell_id!='25C05']
  else:
   for cell,h in cap.groupby('cell_id'):
    if cond.startswith('C') and cell!='25C05':continue
    over=h[h.soh<float(cond[1:])/100]
    if len(over):u=u[(u.cell_id!=cell)|(u.cycle<over.cycle_number.min())]
  if cond in T:src['zhang2020',cond]=u.set_index('spectrum_id')
  src['StateI',cond]=u[u.spectrum_id.str.contains('_stateI_c')].set_index('spectrum_id')
 return src
def check_data(df,truth):
 ck(df.index.is_unique and set(df.index)==set(truth.index),'spectrum coverage')
 ref=truth.loc[df.index];ck(np.array_equal(df.cell_id,ref.cell_id),'cell identity')
 close(df.y_true,ref.target_soh,'label identity');close(df.capacity_cycle,ref.cycle,'cycle match')
def check_fold(row,ref,tree):
 a=row.train_ids.split(';');b=row.test_ids.split(';')
 tr=set(ref.index[ref.cell_id!=row.test_cell]);te=set(ref.index[ref.cell_id==row.test_cell])
 ck(len(a)==len(set(a)) and set(a)<=tr and not set(a)&set(b),'train mismatch')
 ck(len(b)==len(te) and set(b)==te,'test mismatch')
 if tree or len(tr)<=1500:ck(set(a)==tr,'incomplete fold')
 else:ck(len(a)<=1500 and set(ref.loc[a].cell_id)==set(ref.cell_id)-{row.test_cell},'subsampling')
def assess(df,name,row):
 e=(df[name]-df.y_true).to_numpy();ss=((df.y_true-df.y_true.mean())**2).sum()
 close([len(e),np.mean(abs(e)),np.sqrt(e.dot(e)/len(e)),1-e.dot(e)/ss],[row.n,row.MAE,row.RMSE,row.R2],'metrics')
def improvement(l,r,p):close((l-r)/l*100,p,'improvement')
def expected_train(ref,rows,ds):
 seed=np.random.default_rng(42);g=ref.cell_id.to_numpy()
 for c in sorted(set(g)):
  tr=np.flatnonzero(g!=c);cells=np.unique(g[tr]);k=1500//len(cells)
  if len(tr)>1500:
   tr=np.concatenate([ix if len(ix)<=k else seed.choice(ix,k,replace=False) for j in cells for ix in [tr[g[tr]==j]]])
  ck(rows.loc[c].train_ids.split(';')==ref.index[tr].tolist(),ds+' replay mismatch')
def main():
 src=source()
 def rd(name):return pd.read_csv(P/(name+'.csv'))
 tree=rd('tree_oof');gpr=rd('gpr_oof')
 t=rd('tree_splits');g=rd('gpr_splits')
 mets=rd('metrics');comps=rd('comparisons');audit=[];sets={}
 for (ds,tag),ref in src.items():
  is_t=ds=='StateI'
  df=(tree[tree.experiment==tag] if is_t else gpr[(gpr.dataset==ds)&(gpr.threshold==tag)]).set_index('spectrum_id')
  sets[ds,tag]=df
  check_data(df,ref)
  ss=t[t.experiment==tag] if is_t else g[(g.dataset==ds)&(g.threshold==tag)]
  ck(len(ss)==ref.cell_id.nunique()==ss.test_cell.nunique(),'fold count')
  for row in ss.itertuples():
   check_fold(row,ref,is_t)
   if not is_t:close(df.loc[df.cell_id==row.test_cell,'M0'],ref.loc[ref.cell_id!=row.test_cell,'target_soh'].mean(),'train mean')
  if not is_t:
   order=pd.read_csv(v/'processed'/ds/'eis_features.csv',usecols=['spectrum_id']).spectrum_id
   expected_train(ref.loc[order[order.isin(ref.index)]],ss.set_index('test_cell'),ds)
  else:
   for m in ['XGB','LGBM']:
    for j in [1,2]:
     if tag.startswith('C'):
      ids=df.index[df.cell_id=='25C05'];col=m+'_B'+str(j)
      close(df.loc[ids,col],sets[ds,'T00'].loc[ids,col],'25C05 same training')
  audit.append([ds,tag,len(df),len(ss),'PASS'])
 def select(ds,tag,mode):
  h=sets[ds,tag];full=sets[ds,'T00'].loc[h.index]
  if mode=='PAIRED':
   tmp=h[['y_true','cell_id']].copy()
   for col in h:
    tmp[col+'_fixed']=full[col];tmp[col+'_refit']=h[col]
   return tmp
  q=full if mode.startswith('P2') else h
  if mode.endswith('others'):q=q[q.cell_id!='25C05']
  if mode.endswith('25C05'):q=q[q.cell_id=='25C05']
  return q
 for r in mets.itertuples():assess(select(r.dataset,r.condition,r.mode),r.model,r)
 for r in comps.itertuples():
  h=select(r.dataset,r.condition,r.mode)
  a=abs(h[r.left]-h.y_true);b=abs(h[r.right]-h.y_true)
  improvement(a.mean(),b.mean(),r.improvement_pct)
  diff=(b-a).groupby(h.cell_id).mean()
  close([len(diff),(diff<0).sum(),diff.mean()],[r.cells,r.improved,r.mean_delta],'paired cells')
  boot=np.random.default_rng(42).integers(len(diff),size=(10000,len(diff)))
  close(np.quantile(diff.values[boot].mean(1),[.025,.975]),[r.ci025,r.ci975],'CI')
 for ds,num in [('stanford',20),('zhang2020',57)]:
  long=pd.read_csv(v/'processed'/ds/'eis_clean_long.csv',usecols=['spectrum_id','frequency'])
  long=long[long.spectrum_id.isin(src[ds,'T00'].index)]
  inter=set.intersection(*long.groupby('spectrum_id').frequency.apply(set).tolist())
  grid=rd('gpr/'+ds+'_grid');ck(len(inter)==num and set(grid.loc[grid.common,'Hz'])==inter,'grid')
 pd.DataFrame(audit,columns=['dataset','condition','rows','folds','status']).to_csv(P/'verification_results.csv',index=False)
 print('checked',len(audit),'sets',len(mets),'metric rows',len(comps),'paired intervals')
 tests=[]
 def test(label,fn,fail=True):
  try:fn();det=False
  except ValueError:det=True
  tests.append([label,fail,det,fail==det]);ck(fail==det,label)
 h=sets['StateI','T00'];ref=src['StateI','T00']
 row=mets[(mets.dataset=='StateI')&(mets['mode']=='P1')&(mets.model=='XGB_B1')].iloc[0]
 test('T01 zero predictions',lambda:assess(h.assign(XGB_B1=0),'XGB_B1',row))
 test('T02 missing row',lambda:check_data(h.iloc[1:],ref))
 test('T03 duplicate',lambda:check_data(pd.concat([h,h.iloc[:1]]),ref))
 r=t[t.experiment=='T00'].iloc[0].copy();r.train_ids+=';'+r.test_ids.split(';')[0]
 test('T04 leakage',lambda:check_fold(r,ref,True))
 ss=g[(g.dataset=='zhang2020')&(g.threshold=='T20')].set_index('test_cell').copy()
 ids=ss.iloc[0].train_ids.split(';');z=src['zhang2020','T20']
 ids[0]=next(i for i in z.index if i not in ids and z.at[i,'cell_id']==z.at[ids[0],'cell_id'])
 ss.iloc[0,ss.columns.get_loc('train_ids')]=';'.join(ids)
 order=pd.read_csv(v/'processed/zhang2020/eis_features.csv',usecols=['spectrum_id']).spectrum_id
 test('T05 changed one GPR training ID',lambda:expected_train(z.loc[order[order.isin(z.index)]],ss,'zhang2020'))
 for tid,tag in [('T06 beyond cut','T20'),('T07 reinstate 25C05','D2')]:
  q=sets['StateI',tag];extra=h[(h.cell_id=='25C05')&~h.index.isin(q.index)].iloc[:1]
  test(tid,lambda:check_data(pd.concat([q,extra]),src['StateI',tag]))
 r=comps.iloc[0];test('T08 altered improvement',lambda:improvement(r.left_MAE,r.right_MAE,r.improvement_pct+1))
 bad=h.copy();ix=bad.index.to_list();ix[0],ix[1]=ix[1],ix[0];bad.index=ix
 test('T09 switched IDs',lambda:check_data(bad,ref))
 test('T10 reorder only',lambda:check_data(h.sample(frac=1,random_state=42),ref),False)
 pd.DataFrame(tests,columns=['case','expect_detection','detected','pass']).to_csv(P/'negative_test_results.csv',index=False)
 print('fault and shuffle checks passed:',len(tests))
if __name__=='__main__':main()

