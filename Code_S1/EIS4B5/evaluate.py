from detector import grid,params,detect
import pandas as pd,numpy as np
from pathlib import Path
import os
os.chdir(Path(__file__).parent)
read=lambda p:pd.read_csv(p+'.csv',float_precision='round_trip')
o=read('oof');cap=read('capacity');base=o[o.tag=='T00'].set_index('spectrum_id')
models=o.columns[5:].tolist()

target=['25C01','25C05','25C07'];excluded=['25C04','25C06']
rows=[];metrics=[];refs=[];gr=[]
pd.DataFrame(grid,columns=params).to_csv('parameters.csv',index_label='setting')
for tag,frame in o.groupby('tag',sort=False):
 full=tag=='T00'
 frozen=base.loc[frame.spectrum_id].reset_index()
 assert np.array_equal(frozen.SOH_calculated,frame.SOH_calculated)
 for phase,f,methods in ([('P1',frame,models)] if full else [('P2',frozen,['GPR','XGB','LGB']),('P3',frame,models)]):
  for model in methods:
   y=f.SOH_calculated;err=f[model]-y
   metrics.append([tag,phase,model,len(f),f.cell_id.nunique(),abs(err).mean(),np.sqrt((err**2).mean()),1-(err**2).sum()/((y-y.mean())**2).sum(),abs(err).groupby(f.cell_id).mean().mean()])
  for c,z in f.groupby('cell_id'):
   role='target' if c in target else 'other' if c in excluded else 'control'
   q=cap[cap.cell_id==c];x=q.cycle_number.to_numpy();y=q.soh.to_numpy()
   whole=detect(x,y)[0][0];below=np.flatnonzero(y<.8)
   eol=np.interp(.8,y[below[0]-1:below[0]+1][::-1],x[below[0]-1:below[0]+1][::-1]) if len(below) else np.nan
   if not(tag=='D2' or (tag.startswith('C') and c!='25C05')):
    cut=np.flatnonzero(y<int(tag[1:])/100)
    if len(cut):x=x[:cut[0]];y=y[:cut[0]]
   z=z.sort_values('capacity_cycle');t=z.capacity_cycle.to_numpy()
   assert t[-1]<=x[-1] and np.allclose(np.interp(t,x,y),z.SOH_calculated)
   r=detect(x,y);common=detect(t,z.SOH_calculated)
   if phase!='P2':
    refs.append([tag,c,role,len(x),len(t),x[-1],t[-1],eol,whole,*r[0],*common[0][:3]])
   for model in methods:
    p=detect(t,z[model])
    for window,ref in [('own',r),('aligned',common)]:
     a,b=ref[0],p[0];dif=b[0]-a[0]
     visible=bool(whole>=t[0] and whole<=t[-1])
     rows.append([tag,phase,model,window,c,role,len(t),*a,*b,dif,a[1]=='ok' and b[1]=='ok',visible,a[0]-whole if visible else np.nan,b[0]-whole if visible else np.nan])
    if model in ['GPR','XGB','LGB'] and tag.startswith('T'):
     for i,(a,b) in enumerate(zip(r,p)):
      gr.append([tag,phase,model,i,c,role,*a[:3],*b[:3],abs(a[0]-b[0]),a[1]=='ok' and b[1]=='ok'])
def save(name,rows,cols):
 df=pd.DataFrame(rows,columns=cols.split());df.to_csv(name+'.csv',index=False);return df
detail='ref status conf split acceleration second'
pred='pred p_status p_conf p_split p_acceleration p_second'
save('reference',refs,'tag cell role ncap neis cap_end eis_end EOL80 full_ref '+detail+' aligned aligned_status aligned_conf')
save('soh',metrics,'tag phase model n cells MAE RMSE R2 cell_MAE')
pairs=save('pairs',rows,'tag phase model window cell role n '+detail+' '+pred+' error strict full_visible ref_shift pred_vs_full')
sens=save('grid',gr,'tag phase model setting cell role ref status conf pred p_status p_conf abs_error strict')
def summarize(d,keys,name):
 d=d.copy();t=d.role.eq('target');c=d.role.eq('control')
 d['targets']=t;d['controls']=c;d['detected_control']=c&d.pred.notna();d['strict_control']=c&d.p_status.eq('ok')
 d['cap_ok']=t&d.status.eq('ok');d['pred_ok']=t&d.p_status.eq('ok')
 d['paired']=t&d.pred.notna()&d.ref.notna();d['both_ok']=t&d.strict
 d['model_only']=t&d.pred.notna()&d.ref.isna();d['miss']=t&d.pred.isna()&d.ref.notna()
 d['ae']=(d.pred-d.ref).abs().where(t);d['strict_ae']=d.ae.where(d.strict)
 d['le10']=d.ae<=10;d['le20']=d.ae<=20
 ag={k:'sum' for k in 'targets controls detected_control strict_control cap_ok pred_ok paired both_ok model_only miss le10 le20'.split()}
 if 'full_visible' in d:
  d['obs']=d.full_visible&t;d['vs_full']=d.pred_vs_full.abs().where(t);d['full_pairs']=d.vs_full.notna()
  ag.update(obs='sum',full_pairs='sum',vs_full='mean')
 ag.update(ae='mean',strict_ae='mean')
 d.groupby(keys,sort=False).agg(ag).reset_index().to_csv(name+'.csv',index=False)
summarize(pairs,['tag','phase','model','window'],'knee_summary')
summarize(sens,['tag','phase','model','setting'],'grid_summary')
sens['paired']=sens.abs_error.notna();sens['cap_ok']=sens.status=='ok';sens['pred_ok']=sens.p_status=='ok'
sens.groupby(['tag','phase','model','cell','role']).agg(configs=('setting','size'),cap_ok=('cap_ok','sum'),pred_ok=('pred_ok','sum'),paired=('paired','sum'),strict=('strict','sum'),min_ref=('ref','min'),max_ref=('ref','max'),min_pred=('pred','min'),max_pred=('pred','max'),median_abs=('abs_error','median')).to_csv('stability.csv')
print(len(rows),len(gr))
