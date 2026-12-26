"""Cross-check actual GPR checkpoint fingerprints against independent frequency-key reconstruction."""
import pandas as pd,numpy as np,os,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
v=Path(__file__).resolve().parent.parent
sha=lambda b:hashlib.sha256(b).hexdigest()
g=pd.read_csv(P/'gpr_splits.csv');f=pd.read_csv(P/'gpr_oof.csv')
rows=[]
for ds,part in g.groupby('dataset'):
 df=pd.read_csv(v/'processed'/ds/'eis_features.csv',low_memory=False).dropna(subset=['SOH_calculated']).set_index('spectrum_id')
 long=pd.read_csv(v/'processed'/ds/'eis_clean_long.csv',usecols=['spectrum_id','frequency','Z_re','Z_im'])
 long=long[long.spectrum_id.isin(df.index)]
 assert not long.duplicated(['spectrum_id','frequency']).any()
 freq=np.sort(long.frequency.unique())[::-1]
 shared=sorted(set.intersection(*long.groupby('spectrum_id').frequency.apply(set).tolist()),reverse=True)
 index=pd.MultiIndex.from_product([df.index,freq])
 xy=long.set_index(['spectrum_id','frequency'])[['Z_re','Z_im']].reindex(index).values.reshape(len(df),len(freq),2)
 valid=np.isin(freq,shared)
 x={'M1':xy.reshape(len(df),-1),'M1a':xy[:,valid,:].transpose(0,2,1).reshape(len(df),-1),'M2':df[[c for c in df if c.startswith(('stat_','nyq_','band_'))]].values}
 configs={k:sha((P/'fit_gpr.py').read_bytes()+a.tobytes()+df.SOH_calculated.values.tobytes()+';'.join(df.index).encode()) for k,a in x.items()}
 for r in part.itertuples():
  tr=df.index.get_indexer(r.train_ids.split(';'));te=df.index.get_indexer(r.test_ids.split(';'))
  assert tr.min()>=0 and te.min()>=0
  for k in (['M1a'] if r.threshold=='T00' else ['M1','M2']):
   tag='_'.join([ds,r.threshold,r.test_cell,k]);key=sha(configs[k].encode()+tr.tobytes()+te.tobytes())
   data=np.load(P/'gpr'/(tag+'.npz'))
   assert key==str(data['key']),tag
   sub=f[(f.dataset==ds)&(f.threshold==r.threshold)].set_index('spectrum_id').loc[df.index[te]]
   assert np.allclose(sub[k],data['pred'],atol=1e-12,rtol=0)
   rows.append([tag,key,len(tr),len(te),x[k].shape[1],'PASS'])
pd.DataFrame(rows,columns=['fold','input_hash','train_n','test_n','dimensions','status']).to_csv(P/'input_alignment.csv',index=False)
print(len(rows),'GPR input and prediction fingerprints verified')
