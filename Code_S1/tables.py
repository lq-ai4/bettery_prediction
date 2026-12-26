from pathlib import Path
import os,zipfile
import pandas as pd,numpy as np
os.chdir(Path(__file__).resolve().parent)
def read(t):return pd.read_csv(t+'.csv')
a=read('09_metrics/main_baseline_metrics')
b=read('EIS_Lit/metrics')
c=read('EIS4A/metrics')
f=read('EIS4B5/importance')
g=read('EIS4B5/knee_summary')
k=read('EIS4B5/grid').merge(read('EIS4B5/parameters'),on='setting',validate='many_to_one')
t=read('EIS4B5/soh')
q=read('EIS4B5/selection')
n=q.groupby(['tag','rule','selected']).size().reset_index(name='folds')
n['selected']=n.selected+' ('+n.folds.astype(str)+')'
n=n.groupby(['tag','rule']).selected.agg(', '.join).reset_index().rename(columns={'rule':'model'})
t=t[t.phase!='P2'].merge(n,how='left',on=['tag','model'])
t=t[~t.model.str.contains('_old|OMP1')];g=g[~g.model.str.contains('_old|OMP1')]
tables=[('S1_LOCO',a),('S2_Fixed_splits',b),('S3_Observation_windows',c),('S4_Permutation',f),('S5_Nested_and_fixed',t),('S6_Knee_coverage',g),('S7_Detector_grid',k)]
assert len(a)==25 and len(b)==65 and len(c)==300 and len(k)==21780 and k.setting.nunique()==55
d=read('processed/dataset_comparison')
assert len(d)==5 and (d.n_cells.sum(),d.n_spectra.sum(),d.valid_soh.sum())==(318,23524,21877)
pred=read('results/multidataset_baseline/baseline_predictions')
assert len(pred)==21877*3 and not pred.duplicated(['dataset','model','spectrum_id']).any()
assert np.isfinite(pred[['y_true','y_pred']]).all().all()
for p in ['06_raw_gpr/gpr_raw_predictions','07_engineered_gpr/gpr_engineered_predictions','05_mean_baseline/mean_baseline_predictions']:
 r=read(p)
 if 'dataset' not in r:
  r=r.merge(pred.query("model=='GPR'")[['spectrum_id','cell_id','dataset']],on=['spectrum_id','cell_id'],validate='one_to_one',how='left')
 assert len(r)==21877 and not r.duplicated(['dataset','spectrum_id']).any()
 z=r.merge(pred[pred.model=='GPR'],on=['dataset','spectrum_id','cell_id'],validate='1:1')
 assert len(z)==21877 and np.allclose(z.y_true_x,z.y_true_y,rtol=0,atol=1e-10)
assert read('EIS4B5/checks')['pass'].all() and read('EIS4A/negative_test_results')['pass'].all()
assert len(read('EIS4B5/importance_runs'))==15120
with zipfile.ZipFile('Batteries_Tables.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p,d in tables:
  print(p,len(d));z.writestr(p+'.csv',d.to_csv(index=False,float_format='%.10g'))
 z.write('Supplement_README.md')
assert zipfile.ZipFile('Batteries_Tables.zip').testzip() is None


