import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
O=Path(__file__).resolve().parent
ROOT=O.parent
(ROOT/'figures').mkdir(exist_ok=True)
(ROOT/'data').mkdir(exist_ok=True)
d=np.load(O/'gd_1.0.npz'); l=d['losses']; N=l.shape[1]
a=np.lib.stride_tricks.sliding_window_view(l,3,axis=0); a=a-a.mean(axis=2,keepdims=True); c=a.transpose(0,2,1)@a/3
S=(c*c).sum(axis=(1,2))/N-np.trace(c,axis1=1,axis2=2)**2/N**2
t=np.arange(1,len(l)-1)*float(d['eta']); peak=find_peaks(S)[0][-1]; minimum=find_peaks(-S)[0][-1]
x=t-t[peak]; y=S/S[peak]; logy=np.log(y)
central=(abs(x)<=50); tail=(t>=t[minimum]); fit_core=(tail)&(y>=1e-3)
print('peak',t[peak],S[peak],'minimum',t[minimum], 'last',y[-1], 'core',t[fit_core][[0,-1]])
models=['Gaussian','Gompertz','Saxe (α=1)','Saxe (α=2)','Generalized Saxe']
def shape(m,x,p):
 b=np.exp(p[0]); u=b*x
 if m=='Gaussian': return -u*u/2
 if m=='Gompertz': return 4*(u-np.expm1(np.clip(u,-700,700)))
 alpha=1. if m=='Saxe (α=1)' else 2. if m=='Saxe (α=2)' else p[1]
 z0=np.log(alpha/2)
 if alpha==1: z=z0+u
 else:
  z=np.zeros_like(u); z[u==0]=z0
  for sign in [-1,1]:
   mask=sign*u>0
   if not np.any(mask): continue
   ts=u[mask]; sol=solve_ivp(lambda t,z: np.exp(-(alpha-1)*np.logaddexp(0,-z)),(0,ts[np.argmax(abs(ts))]),[z0],dense_output=True,rtol=2e-9,atol=2e-10)
   z[mask]=sol.sol(ts)[0]
 return 4*(-alpha*np.logaddexp(0,-z)-2*np.logaddexp(0,z)+alpha*np.logaddexp(0,-z0)+2*np.logaddexp(0,z0))
def fit(m,mask,log):
 initial=[np.log(.1 if m=='Gaussian' else .05)]
 low=[np.log(1e-5)]; high=[np.log(.4)]
 if m=='Generalized Saxe':initial+=[1.16]; low+=[1.]; high+=[2.]
 def resid(p):
  z=shape(m,x[mask],p); return (z-logy[mask]) if log else (np.exp(z)-y[mask])
 r=least_squares(resid,initial,bounds=(low,high),max_nfev=100)
 return r.x
lin={m:fit(m,central,False) for m in models}
log={m:fit(m,tail,True) for m in models}
core={m:fit(m,fit_core,True) for m in models}
def rmse(m,p,mask): return np.sqrt(np.mean(((shape(m,x[mask],p)-logy[mask])/np.log(10))**2))
for m in models:
 R2=1-np.sum((np.exp(shape(m,x[central],lin[m]))-y[central])**2)/np.sum((y[central]-y[central].mean())**2)
 print(m,'lin',lin[m], 'R2',R2, 'core logrmse',rmse(m,core[m],fit_core),'full log',log[m],rmse(m,log[m],tail),'core params',core[m], 'core->tail rmse',rmse(m,core[m],tail & (t>t[fit_core][-1])))
fig,ax=plt.subplots(2,1,figsize=(10,8.3),sharex=True,layout='constrained')
for i,(pmap,title) in enumerate([(lin,'Original linear-scale fits (peak ±50 updates)'),(log,'Refitted to log-SHC (updates 60–349)')]):
 ax[i].plot(t[tail],logy[tail]/np.log(10),color='black',lw=2.8,label='Measured GD SHC',zorder=7)
 for m in models:
  ax[i].plot(t[tail],shape(m,x[tail],pmap[m])/np.log(10),lw=1.75,ls='--',label=m+(f' ({pmap[m][1]:.2f})' if m=='Generalized Saxe' else ''))
 if i==0:ax[i].axvspan(t[peak]-50,t[peak]+50,color='gray',alpha=.10,label='Fitting interval')
 ax[i].axvline(t[peak],color='gray',ls=':',lw=1)
 ax[i].set_ylim(-9,.3);ax[i].set_xlim(t[minimum],t[-1]);ax[i].grid(alpha=.23);ax[i].set_title(title);ax[i].set_ylabel(r'$\log_{10}(\mathrm{SHC}/\mathrm{SHC}_{\max})$');ax[i].legend(fontsize=8,loc='lower left',ncol=2)
ax[-1].set_xlabel(r'GD time $\tau=\eta n$ ($\eta=1$)')
fig.suptitle('Discriminating peak models using the tails',fontsize=16)
fig.savefig(ROOT/'figures/gd_shc_log_tail_comparison.png',dpi=165)
plt.close(fig)
# Core log fit + heldout tails as a second figure, all models fit the same core
fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained')
ax.plot(t[tail],logy[tail]/np.log(10),color='black',lw=2.8,label='Measured GD SHC',zorder=7)
for m in models:ax.plot(t[tail],shape(m,x[tail],core[m])/np.log(10),lw=1.75,ls='--',label=m+(f' ({core[m][1]:.2f})' if m=='Generalized Saxe' else ''))
ax.axvspan(t[fit_core][0],t[fit_core][-1],color='gray',alpha=.12,label='Fit ≥ 0.001 of peak');ax.set_ylim(-9,.3);ax.set_xlim(t[minimum],t[-1]);ax.grid(alpha=.23);ax.legend(fontsize=9,loc='lower left',ncol=2);ax.set_xlabel('GD time (updates)');ax.set_ylabel(r'$\log_{10}(\mathrm{SHC}/\mathrm{SHC}_{\max})$');ax.set_title('Log-space fit of the central three decades, extrapolated to the tails')
fig.savefig(ROOT/'figures/gd_shc_log_core_extrapolation.png',dpi=165)
np.savez(ROOT/'data/gd_shc_log_data.npz',time=t,shc=S,normalized_shc=y,peak_time=t[peak],losses=l)
