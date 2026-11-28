"""Fixed-rate Adam initialization sweep; original dataset, architecture and seed.
Run from project directory: python run_revision.py. Training time tau = update * lr / 0.001.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[key]='1'
from pathlib import Path
import sys, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import ConvexHull, QhullError
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'output/optimization_strings_dense'))
from train import initialize, unpack

def signed_gap(h, labels):
    """Maximum projected gap over convex hull edge normals; positive iff separable for nondegenerate hulls."""
    p,q=h[labels<0],h[labels>0];axes=[]
    for v in (p,q):
        try: v=v[ConvexHull(v).vertices]
        except QhullError: pass
        e=np.roll(v,-1,axis=0)-v
        n=np.column_stack((-e[:,1],e[:,0]));length=np.linalg.norm(n,axis=1)
        axes.append(n[length>1e-12]/length[length>1e-12,None])
    n=np.concatenate(axes)
    if not len(n): return np.linalg.norm(p.mean(0)-q.mean(0))
    P=p@n.T;Q=q@n.T
    return float(np.maximum(Q.min(0)-P.max(0),P.min(0)-Q.max(0)).max())

def run(job):
    sigma,lr,end,dataset,record_gap=job
    name=f'{dataset}_s{sigma:g}_lr{lr:g}';out=ROOT/'runs';out.mkdir(exist_ok=True)
    d=np.load(ROOT/'output/classification_2d'/f'{dataset}.npz');x=d['inputs'];y=d['labels'];target=np.c_[1.5*y,np.zeros(len(y))]
    p=initialize(0,sigma);m=np.zeros_like(p);v=np.zeros_like(p);losses=[];gaps=[];gapt=[];affine=[]
    dt=lr/0.001;steps=round(end/dt);gap_stride=max(1,round(2/dt))
    for n in range(steps+1):
        h=x.copy();cache=[];states=[h]
        for a in p:
            A,b,B,c=unpack(a);u=np.tanh(h@A+b);cache.append((h,u));h=h+(u@B+c)/64;states.append(h)
        err=h-target;losses.append(np.mean(err**2,axis=1))
        if record_gap and n%gap_stride==0 and n*dt<=450:
            gaps.append([signed_gap(hh,y) for hh in states]);gapt.append(n*dt)
            denominator=max(np.linalg.norm(h-h.mean(0)),1e-14)
            affine.append([np.linalg.norm(np.c_[hh,np.ones(len(hh))]@np.linalg.lstsq(np.c_[hh,np.ones(len(hh))],h,rcond=None)[0]-h)/denominator for hh in states])
        if n==steps: break
        grad=np.empty_like(p);dh=2*err/err.size
        for j in range(63,-1,-1):
            A,b,B,c=unpack(p[j]);hh,u=cache[j];dv=dh/64;da=(dv@B.T)*(1-u*u);grad[j]=np.r_[(hh.T@da).ravel(),da.sum(0),(u.T@dv).ravel(),dv.sum(0)];dh=dh+da@A.T
        m=.9*m+.1*grad;v=.999*v+.001*grad*grad;p-=lr*(m/(1-.9**(n+1)))/(np.sqrt(v/(1-.999**(n+1)))+1e-8)
        if n%round(400/dt)==0: print(name,n*dt,float(np.mean(losses[-1])),flush=True)
    losses=np.asarray(losses);t=np.arange(len(losses))*dt
    half=round(1/dt);win=2*half+1;window=np.arange(-half,half+1)*dt;var=window.var()
    # Gram of centered loss samples has the same nonzero eigenvalues as the loss covariance.
    vloss=np.lib.stride_tricks.sliding_window_view(losses,win,axis=0);vloss=vloss-vloss.mean(axis=-1,keepdims=True)
    gram=vloss.transpose(0,2,1)@vloss/win;N=len(x)
    S=((gram*gram).sum(axis=(1,2))/N-np.trace(gram,axis1=1,axis2=2)**2/N**2)/var**2
    np.savez_compressed(out/f'{name}.npz',time=t,losses=losses,shc_time=t[half:-half],shc=S,gap_time=gapt,gap=gaps,affine=affine,lr=lr,sigma=sigma,params=p)
    print('DONE',name,float(losses[-1].mean()),flush=True)
    return name

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--lr',type=float,default=0.00025);ap.add_argument('--end',type=float,default=1700);ap.add_argument('--scales',nargs='+',type=float,default=[.1,.046415888336,.0215443469,.01]);ap.add_argument('--skip-baseline',action='store_true');args=ap.parse_args()
    jobs=[(s,args.lr,args.end,'crescents',False) for s in args.scales]
    jobs=[job for job in jobs if not (ROOT/'runs'/f'{job[3]}_s{job[0]:g}_lr{job[1]:g}.npz').exists()]
    if not args.skip_baseline: jobs += [(1,args.lr,args.end,'crescents',True),(1,args.lr,args.end,'blobs',False)]
    with ProcessPoolExecutor(max_workers=4) as pool: list(pool.map(run,jobs))
