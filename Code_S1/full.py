from pipeline import *
os.environ.update(EIS_RAW=str(raw),OMP_WAIT_POLICY='PASSIVE',EIS_JOBS='7',PYTHONUTF8='1')
os.environ.pop('OMP_NUM_THREADS',None)
a=root/'EIS4A';b=root/'EIS4B5';l=root/'EIS_Lit'
for d in '02_data_audit 04_training_splits 05_mean_baseline 06_raw_gpr 07_engineered_gpr 09_metrics 10_statistical_analysis'.split(): (root/d).mkdir(exist_ok=True)
def do(folder,name,*args):
 run((folder.name+'_' if name=='verify' else '')+name+('_'+args[0] if args else ''),folder/(name+'.py'),*args,cwd=folder if folder!=src else root)
def baseline():
 do(root,'run_stage3')
 do(a,'audit_sources')
 do(a,'fit_gpr')
 do(a,'match_inputs')
def tree():
 do(src,'multidataset_baseline')
 do(a,'fit_tree')
 do(b,'xgb_original')
 do(src,'eis_model_optimization_stage4A')
def compute():
 with cf.ThreadPoolExecutor(5) as pool:
  fs=[pool.submit(f,*args) for f,args in [(baseline,()),(tree,()),(do,(b,'nested','gpr')),(do,(b,'nested','tree')),(do,(l,'compare'))]]
  for j in cf.as_completed(fs):
   if j.exception():print(j.exception(),flush=True)
  for j in fs:j.result()
def finish():
 do(root,'analyze_stage3')
 for m in ['analyze','verify']:do(a,m)
 for m in ['aggregate','evaluate','crosscheck','verify','importance']:do(b,m)
if __name__=='__main__':
 if len(sys.argv)!=1:raise ValueError('Run full.py with no arguments')
 if len(sys.argv)==1:
  if (root/'processed').exists():raise RuntimeError('Use a clean extraction for a new run')
  do(root,'provenance')
  prep()
  do(root,'state')
 compute()
 finish()
 do(root,'tables')


