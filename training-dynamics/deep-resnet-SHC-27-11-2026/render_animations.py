"""Reproduce the three training GIFs using the fixed-LR Adam sweep."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import sys
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"output/optimization_strings_dense"))
from train import initialize, unpack
LR=2.5e-4
DT=LR/.001
RUNS=[("standard",1.,400,5,95),("0p1",.1,950,5,95),("0p01",.01,1120,8,72)]

def render(job):
    name,sigma,end,stride,nframes=job
    with np.load(ROOT/"output/classification_2d/crescents.npz") as d:
        X=d["inputs"]; y=d["labels"]
    target=np.c_[1.5*y,np.zeros(len(y))]
    p=initialize(0,sigma); m=np.zeros_like(p); v=np.zeros_like(p)
    snaps=[]; steps=[]; losses=[]
    nsteps=round(end/DT)
    for n in range(nsteps+1):
        record=n%stride==0 or n==nsteps
        h=X.copy(); cache=[]; states=[h.copy()] if record else None
        for a in p:
            A,b,B,c=unpack(a); u=np.tanh(h@A+b); cache.append((h,u)); h=h+(u@B+c)/64
            if record: states.append(h.copy())
        err=h-target
        if record: snaps.append(np.array(states)); steps.append(n); losses.append(np.mean(err**2))
        if n==nsteps: break
        grad=np.empty_like(p); dh=2*err/err.size
        for j in range(63,-1,-1):
            A,b,B,c=unpack(p[j]); hh,u=cache[j]; dv=dh/64
            da=(dv@B.T)*(1-u*u)
            grad[j]=np.r_[(hh.T@da).ravel(),da.sum(0),(u.T@dv).ravel(),dv.sum(0)]
            dh=dh+da@A.T
        m=.9*m+.1*grad; v=.999*v+.001*grad*grad
        p-=LR*(m/(1-.9**(n+1)))/(np.sqrt(v/(1-.999**(n+1)))+1e-8)
    snaps=np.asarray(snaps); steps=np.asarray(steps); losses=np.asarray(losses)
    rem=np.sqrt(np.mean(np.sum((snaps-snaps[-1])**2,axis=-1),axis=(1,2)))
    cut=int(np.flatnonzero(np.maximum.accumulate(rem[::-1])[::-1]<=.06)[0])
    arc=np.r_[0,np.cumsum(np.sqrt(np.mean(np.sum(np.diff(snaps[:cut+1],axis=0)**2,axis=-1),axis=(1,2))))]
    chosen=np.unique(np.rint(np.interp(np.linspace(0,arc[-1],min(nframes,cut+1)),arc,np.arange(cut+1))).astype(int))
    z=np.arange(65)/64; colors=np.where(y>0,"#ad819f","#638fa9")
    fig=plt.figure(figsize=(5.3,5),dpi=95); ax=fig.add_subplot(111,projection="3d")
    ax.set(xlim=(-2.4,2.4),ylim=(-2,2),zlim=(0,1),xlabel="$h_1$",ylabel="$h_2$",zlabel="Depth")
    ax.view_init(23,-58); ax.set_box_aspect((1,1,1.25))
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.pane.set_facecolor((.97,.98,.99,1)); axis._axinfo["grid"]["color"]=(.8,.85,.9,.25)
    ax.scatter([-1.5,1.5],[0,0],[1,1],c=["#638fa9","#ad819f"],marker="*",s=90,depthshade=False)
    lines=Line3DCollection([],colors=colors,alpha=.55,linewidths=.85); ax.add_collection3d(lines,autolim=False)
    pts=ax.scatter(X[:,0],X[:,1],np.ones(len(X)),c=colors,s=12,depthshade=False)
    title=ax.set_title("",fontsize=11); fig.subplots_adjust(left=.04,right=.95,bottom=.05,top=.9)
    frames=[]
    for i in chosen:
        a=snaps[i]; lines.set_segments([np.c_[a[:,j],z] for j in range(a.shape[1])])
        pts._offsets3d=(a[-1,:,0],a[-1,:,1],np.ones(len(X)))
        title.set_text(f"σ={sigma:g} · Adam η={LR:g}\nτ={steps[i]*DT:.1f} · MSE {losses[i]:.2e}")
        fig.canvas.draw(); frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()))
    plt.close(fig)
    out=ROOT/"animations"/f"crescent_strings_sigma_{name}.gif"
    out.parent.mkdir(exist_ok=True)
    frames[0].save(out,save_all=True,append_images=frames[1:],duration=[50]*(len(frames)-1)+[250],loop=0,optimize=True)
    print("Rendered",out.name,len(frames),flush=True)
    return dict(sigma=sigma,lr=LR,seed=0,final_mse=float(losses[-1]),displayed_updates=steps[chosen].tolist(),cutoff_time=float(steps[cut]*DT),frames=len(frames))

if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(render,RUNS))
    (ROOT/"results").mkdir(exist_ok=True)
    (ROOT/"results"/"animation_summary.json").write_text(json.dumps(results,indent=2)+"\n")
