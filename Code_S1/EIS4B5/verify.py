import pandas as pd,numpy as np
from pathlib import Path
import nested as n
read=lambda p:pd.read_csv(p+'.csv',float_precision='round_trip')
s=read('splits');o=read('oof');z=read('selection');inner=read('inner')
a=read('pairs');g=read('grid');k=read('knee_summary');r=read('reference')
checks=[]
def verify(name,test):
 checks.append([name,bool(test)])
def identity(t):
 return not t.duplicated(['tag','spectrum_id']).any() and set(t.tag)==set(n.scenarios) and all(set(q.spectrum_id)==set(n.ids[n.subset(tag)]) for tag,q in t.groupby('tag'))
def validfold(f):
 for row in f.itertuples():
  a,b,t=[set(x.split(';')) for x in (row.preprocessing_ids,row.fit_ids,row.eval_ids)]
  if not(len(a)==row.n_pre and len(b)==row.n_fit and len(t)==row.n_eval and b<=a and a.isdisjoint(t)):return False
  if row.fold and any(x.startswith(row.cell+'_') for x in a|t):return False
 return True
jobs,plan=n.plan()
verify('fold plan replay including complete sampling order',s.equals(plan))
verify('train test ids',validfold(s))
verify('all OOF spectra exactly once',identity(o))
verify('131 outer and 393 inner splits',len(s)==524 and sum(s.fold==0)==131)
verify('8 scores per inner split including two thread controls',len(inner)==393*8 and not inner.duplicated(['tag','cell','fold','candidate']).any())
verify('all OOF finite',np.isfinite(o.iloc[:,4:].values).all())
verify('every inner holdout cell partition',all(set(f.eval_ids.iloc[0].split(';'))==set(n.ids[(n.cells==c)&n.subset(tag)]) and sorted(';'.join(f.eval_ids.iloc[1:]).split(';'))==sorted(f.preprocessing_ids.iloc[0].split(';')) for (tag,c),f in s.groupby(['tag','cell'])))
verify('T20 C20 identical',o[o.tag=='T20'].iloc[:,1:].reset_index(drop=True).equals(o[o.tag=='C20'].iloc[:,1:].reset_index(drop=True)))
verify('truncation counts',o.groupby('tag').size().reindex(['T00','T20','T40','T50','T60','T80']).tolist()==[2741,2683,2523,2435,2359,1049])
verify('no 25C05 D2',not o.query("tag=='D2'").cell_id.eq('25C05').any())
verify('old detector agreement 48 trajectories',len(read('crosscheck'))==48 and read('crosscheck').pass_test.all())
verify('55 unique parameter sets',len(read('parameters').iloc[:,1:].drop_duplicates())==55 and len(g)==11*3*12*55)
verify('reference after 80 percent',all(r.query("tag=='T00' and role=='target'").eval('ref>EOL80')))
verify('finite paired errors only',np.allclose(a.error,a.pred-a.ref,equal_nan=True))
verify('strict requires two reliable detections',a.strict.eq((a.status=='ok')&(a.p_status=='ok')&a.conf.isin(['MEDIUM','HIGH'])&a.p_conf.isin(['MEDIUM','HIGH'])).all())
verify('full rebuilt LGB candidate MAE',abs(k.query("tag=='T00' and model=='LGB' and window=='own'").ae.iloc[0]-7.716194)<1e-4)
verify('default grid against main',np.allclose(g[g.setting==0].abs_error,a[(a.window=='own')&a.model.isin(['GPR','XGB','LGB'])&a.tag.str.startswith('T')].error.abs(),equal_nan=True))
verify('negative duplicate',not identity(pd.concat([o,o.iloc[:1]])))
verify('negative missing',not identity(o.iloc[1:]))
bad=s.iloc[:1].copy();bad.loc[0,'fit_ids']=bad.eval_ids.iloc[0]+';'+bad.fit_ids.iloc[0]
verify('negative contamination',not validfold(bad))
verify('all decisions available',len(z)==131*8 and not z.duplicated(['tag','cell','rule']).any())
choice=True
for (tag,c),f in inner.groupby(['tag','cell']):
 means=f.groupby('candidate').mae.mean()
 weighted=(f.mae*f.n).groupby(f.candidate).sum()/f.n.sum()*8
 outer=o[(o.tag==tag)&(o.cell_id==c)]
 for row in z[(z.tag==tag)&(z.cell==c)].itertuples():
  m=row.rule.split('_')[0];v=weighted if '_' in row.rule else means
  v=v[~v.index.str.startswith('OMP1')] if m=='joint' else v[v.index.str.startswith(m)]
  choice &= abs(v[row.selected]-v.min())<1e-10 and abs(row.mae-v.min())<1e-10
  if m!='OMP1':choice &= np.allclose(outer[row.rule],outer[row.selected])
verify('inner selection and OOF correspondence',choice)
d=pd.DataFrame(checks,columns=['test','pass']);d.to_csv('checks.csv',index=False)
print(d[~d['pass']],d['pass'].sum(),len(d));assert d['pass'].all()
