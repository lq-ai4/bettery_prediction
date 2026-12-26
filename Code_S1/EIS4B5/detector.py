from functools import lru_cache
import itertools
import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.signal import find_peaks
params=['smooth','accel','edge','start','drop','ambiguity','stable','points']
default=(10,1.3,.05,.15,.05,.8,.1,20)
grid=[a+default[3:] for a in itertools.product([3,5,10,15,30],[1.1,1.3,1.5],[.02,.05,.1])]
for i,vals in enumerate([[.1,.2],[.03,.1],[.7,.9],[.05,.15],[15,30]],3):
 for val in vals:grid.append(default[:i]+(val,)+default[i+1:])
grid.remove(default);grid.insert(0,default)
def change(x,y):
 def sse(x,y):
  a,b,c,d,e=[np.cumsum(z)[1:-1] for z in (x,y,x*x,y*y,x*y)]
  n=np.arange(2,len(y))
  return d-b*b/n-(e-a*b/n)**2/(c-a*a/n)
 return x[2+np.argmin(sse(x,y)[:-1]+sse(x[::-1],y[::-1])[:-1][::-1])]
@lru_cache(None)
def curve(xb,yb):
 x=np.frombuffer(xb);y=np.frombuffer(yb);n=len(y);span=np.ptp(x)
 assert np.all(np.diff(x)>0) and np.isfinite(y).all()
 if n<15:return [(np.nan,'short','NA',np.nan,np.nan,np.nan)]*55
 t=np.linspace(0,1,600);u=(x-x.min())/span;v=np.arange(n)/(n-1)
 d=np.diff(y);sigma=1.4826*np.median(abs(d-np.median(d)))/np.sqrt(2)
 ss=np.sum((y-y.mean())**2)
 base=(n-np.sqrt(2*n))*sigma**2/ss if ss else 0
 bw=change(x,y);profile={}
 for m in [3,5,10,15,30]:
  s=m*base*ss;f=UnivariateSpline(u,y,s=s)
  a=f.derivative()(t);b=f.derivative(2)(t);k=abs(b)/np.power(1+a*a,1.5)
  p=find_peaks(k)[0];p=p[b[p]<0];p=p[np.argsort(-k[p],kind='stable')]
  if not np.array_equal(u,v):a=UnivariateSpline(v,y,s=s).derivative()(t)
  early=a[(t>=.15)&(t<=.35)].mean()
  ratio=abs(a[(t>=.65)&(t<=.85)].mean()/early) if early else np.nan
  profile[m]=p,k,ratio
 @lru_cache(None)
 def peak(m,start,end):
  p,k,_=profile[m];p=p[(p>=int(600*start))&(p<=int(600*(1-end)))]
  return (x.min()+t[p[0]]*span,k[p[1]]/k[p[0]] if len(p)>1 else 0) if len(p) else (np.nan,np.nan)
 result=[]
 for m,acc,end,start,drop,amb,tol,minimum in grid:
  ratio=profile[m][2];loc,sec=peak(m,start,end)
  pos=[peak(j,start,end)[0] for j in [3,10,30]];pos=[q for q in pos if np.isfinite(q)]
  reason='short' if n<minimum else 'drop' if y[0]-y[-1]<drop else 'accel' if not ratio>=acc else 'no_peak' if not np.isfinite(loc) else 'sweep' if len(pos)<2 else ''
  if reason:result.append((np.nan,reason,'NA',bw,ratio,sec));continue
  agree=abs(bw-loc)<=.10*span
  conf=('HIGH' if len(pos)==3 else 'MEDIUM') if max(pos)-min(pos)<=tol*span else ('MEDIUM' if agree else 'LOW')
  result.append((loc,'disagree' if not agree else 'multiple' if sec>=amb else 'ok',conf,bw,ratio,sec))
 return result
def detect(x,y):
 return curve(np.asarray(x,dtype='float64').tobytes(),np.asarray(y,dtype='float64').tobytes())
