"""Build the summary and resolution-limited SVG plot data from dense recorded runs."""
import json
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks, peak_widths
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parent
LR=.00025
SCALES=[.1,.046415888336,.0215443469,.01]
ALPH='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_'
def load(s,lr=LR,dataset='crescents'):
    return np.load(ROOT/'runs'/f'{dataset}_s{s:g}_lr{lr:g}.npz')
def log10(x): return np.log10(np.maximum(x,1e-300))
def peak(d):
    t,s=d['shc_time'],d['shc'];i=np.argmax(np.where(t>150,s,0));return i

def metrics(d):
    t,s=d['shc_time'],d['shc'];i=peak(d);w=peak_widths(s,[i],rel_height=.5)[0][0]*(t[1]-t[0]);return dict(sigma=float(d['sigma']),lr=float(d['lr']),peak_time=float(t[i]),peak_shc=float(s[i]),fwhm=float(w),peak_width_updates=float(w/(t[1]-t[0])),final_mse=float(d['losses'][-1].mean()))

def rdp(p,tol=1.2):
    if len(p)<3:return p
    v=p[-1]-p[0];n=np.linalg.norm(v)
    if n==0:d=np.linalg.norm(p-p[0],axis=1)
    else:d=np.abs(v[0]*(p[:,1]-p[0,1])-v[1]*(p[:,0]-p[0,0]))/n
    j=int(np.argmax(d))
    if d[j]<=tol:return p[[0,-1]]
    return np.concatenate([rdp(p[:j+1],tol)[:-1],rdp(p[j:],tol)])

def encode(x,y,xlim,ylim,tol=1.2):
    p=np.stack([(x-xlim[0])/(xlim[1]-xlim[0]),(y-ylim[0])/(ylim[1]-ylim[0])],1)*1000
    keep=(p[:,0]>=0)&(p[:,0]<=1000)&np.isfinite(p[:,1]);p=p[keep];p[:,1]=np.clip(p[:,1],0,1000)
    q=np.rint(rdp(p,tol)).astype(int).ravel();return ''.join(ALPH[v//64]+ALPH[v%64] for v in q)

def shape(alpha,b,x):
    """Log normalized Saxe SHC. z=log(a/(s-a)); peak z0=log(alpha/2)."""
    z0=np.log(alpha/2);z=np.full_like(x,z0,dtype=float)
    for sign in (-1,1):
        m=sign*x>0
        if m.any():
            xx=b*x[m];sol=solve_ivp(lambda t,z:np.exp(-(alpha-1)*np.logaddexp(0,-z)),(0,xx[np.argmax(abs(xx))]),[z0],dense_output=True,rtol=1e-8,atol=1e-10)
            z[m]=sol.sol(xx)[0]
    return 4*(-alpha*np.logaddexp(0,-z)-2*np.logaddexp(0,z)+alpha*np.logaddexp(0,-z0)+2*np.logaddexp(0,z0))

def heatmap(g,vmin,vmax):
    # Display grid every 8 scaled-time units, every 2 layers; 16-level colors.
    u=g[::4,::2].T[::-1];q=np.rint(np.clip((u-vmin)/(vmax-vmin),0,1)*15).astype(int)
    from itertools import groupby
    return {'nx':q.shape[1],'ny':q.shape[0],'rows':[''.join(ALPH[k]+ALPH[len(list(v))] for k,v in groupby(row)) for row in q]}

def main():
    runs=[load(s) for s in SCALES];d=load(1);i=peak(d);t=d['shc_time'];s=d['shc'];tp=float(t[i]);y=s/s[i];x=t-tp
    mins=find_peaks(-s)[0];start=float(t[mins[mins<i][-1]])
    core=(abs(x)<=50);p=least_squares(lambda p:np.exp(shape(p[0],np.exp(p[1]),x[core]))-y[core],[1.2,np.log(.055)],bounds=([.3,np.log(1e-4)],[4,np.log(1.)])).x
    alpha=float(p[0]);b=float(np.exp(p[1]));z=shape(alpha,b,x);r2=1-float(np.sum((np.exp(z[core])-y[core])**2)/np.sum((y[core]-y[core].mean())**2))
    gt=d['gap_time'];g=d['gap'];aff=d['affine'];sep=float(gt[(g>0).any(1)][0]);base=metrics(d)
    xx=(0,1700);ly=(-4.5,.3);sy=(-16,-2.5);sep_xlim=(0,448);fit_xlim=(tp-65,tp+65);log_xlim=(start,448)
    data={'init':{'xlim':list(xx),'mse_ylim':list(ly),'shc_ylim':list(sy),'curves':[{'sigma':s,'mse':encode(r['time'],log10(r['losses'].mean(1)),xx,ly),'shc':encode(r['shc_time'],log10(r['shc']),xx,sy)} for s,r in zip(SCALES,runs)]},'sep':{'xlim':list(sep_xlim),'ylim':[-15,-3],'peak':tp,'first':sep,'shc':encode(t,log10(s),sep_xlim,(-15,-3)),'gap':heatmap(g,-2,2),'affine':heatmap(aff,0,.6),'boundary':encode(gt[(g>0).any(1)],np.argmax(g[(g>0).any(1)]>0,axis=1)/64,sep_xlim,(0,1))},'fit':{'peak':tp,'alpha':alpha,'b':b,'r2':r2,'fit_interval':[tp-50,tp+50],'linear_xlim':list(fit_xlim),'log_xlim':list(log_xlim),'linear':[encode(t,y,fit_xlim,(0,1.04)),encode(t,np.exp(z),fit_xlim,(0,1.04))],'log':[encode(t,log10(y),log_xlim,(-12,.2)),encode(t,z/np.log(10),log_xlim,(-12,.2))]}}
    summary={'lr':LR,'seed':0,'width':64,'depth':64,'time':'tau = update * lr / 0.001','window_span_tau':2,'window_checkpoints':9,'initialization_sweep':[metrics(r) for r in runs],'baseline':base,'first_separable_tau':sep,'fit':{'alpha':alpha,'b':b,'r2_core':r2,'interval':data['fit']['fit_interval']},'half_lr_check':[metrics(load(s,.000125)) for s in [.1,.01]]}
    out=ROOT/'results';out.mkdir(exist_ok=True);(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(out/'plot_data.json').write_text(json.dumps(data,separators=(',',':'))+'\n');print(json.dumps(summary,indent=2));print('plot data bytes',(out/'plot_data.json').stat().st_size)
if __name__=='__main__':main()
