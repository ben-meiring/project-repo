"""Render the three fixed-LR Adam runs on a synchronized full-training clock."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import sys
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "output/optimization_strings_dense"))
from train import initialize, unpack

LR = 2.5e-4
DT = LR / .001
END = 1700
STRIDE = 20
SIGMAS = (1., .1, .01)
DURATION_MS = 11000
HOLD_FRAMES = 20

def train(sigma):
    with np.load(ROOT / "output/classification_2d/crescents.npz") as d:
        x, y = d["inputs"], d["labels"]
    target = np.c_[1.5*y, np.zeros(len(y))]
    p = initialize(0, sigma)
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    snapshots, steps, losses = [], [], []
    nsteps = round(END / DT)
    for n in range(nsteps+1):
        record = n % STRIDE == 0 or n == nsteps
        h = x.copy()
        cache = []
        states = [h.copy()] if record else None
        for a in p:
            A,b,B,c = unpack(a)
            u = np.tanh(h @ A + b)
            cache.append((h,u))
            h = h + (u @ B + c)/64
            if record:
                states.append(h.copy())
        err = h - target
        if record:
            snapshots.append(np.array(states))
            steps.append(n)
            losses.append(float(np.mean(err**2)))
        if n == nsteps:
            break
        grad = np.empty_like(p)
        dh = 2*err/err.size
        for j in range(63,-1,-1):
            A,b,B,c = unpack(p[j])
            hh,u = cache[j]
            dv = dh/64
            da = (dv @ B.T)*(1-u*u)
            grad[j] = np.r_[(hh.T @ da).ravel(), da.sum(0),
                            (u.T @ dv).ravel(), dv.sum(0)]
            dh = dh + da @ A.T
        m = .9*m + .1*grad
        v = .999*v + .001*grad*grad
        p -= LR*(m/(1-.9**(n+1)))/(np.sqrt(v/(1-.999**(n+1)))+1e-8)
    print("Completed sigma",sigma,"final MSE",losses[-1],flush=True)
    return dict(sigma=sigma, y=y, snapshots=np.array(snapshots),
                steps=np.array(steps), losses=np.array(losses))

def render(runs):
    steps = runs[0]["steps"]
    assert len(steps) == 341 and steps[0] == 0 and steps[-1]*DT == END
    for run in runs:
        assert np.array_equal(run["steps"],steps)
    # Match the approved preview's fixed camera, common axes and muted colors.
    fig = plt.figure(figsize=(11.4,4.52), dpi=100, facecolor="#fafbfc")
    ink = "#263241"
    header = fig.text(.5,.973,"",ha="center",va="top",fontsize=13,
                      weight="bold",color=ink)
    for boundary in (1/3, 2/3):
        fig.add_artist(Line2D([boundary,boundary],[.045,.916],
                             transform=fig.transFigure,color="#d9dfe7",lw=.6))
    fig.add_artist(Rectangle((.016,.014),.968,.012,transform=fig.transFigure,
                             color="#e0e5eb",lw=0))
    progress = Rectangle((.016,.014),.001,.012,transform=fig.transFigure,
                         color="#68788d",lw=0)
    fig.add_artist(progress)
    panels = []
    z = np.arange(65)/64
    for k, run in enumerate(runs):
        ax = fig.add_axes([k/3+.014,.055,1/3-.025,.86],projection="3d",
                          facecolor="#fafbfc")
        ax.set(xlim=(-4.8,4.8),ylim=(-3.5,3.5),zlim=(0,1),
               xticks=[-4,-2,0,2,4],yticks=[-3,0,3],zticks=[0,.5,1],
               xlabel="$h_1$",ylabel="$h_2$",zlabel="Depth")
        ax.view_init(23,-58)
        ax.set_box_aspect((1,1,1.25))
        ax.tick_params(labelsize=8,pad=0)
        ax.xaxis.label.set_size(9);ax.yaxis.label.set_size(9)
        ax.zaxis.label.set_size(9)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.pane.set_facecolor((.97,.98,.99,1))
            axis.pane.set_edgecolor("#e1e6ec")
            axis._axinfo["grid"]["color"]=(.78,.82,.87,.30)
        colors = np.where(run["y"]>0,"#ad819f","#638fa9")
        ax.scatter([-1.5,1.5],[0,0],[1,1],c=["#638fa9","#ad819f"],
                   marker="*",s=80,depthshade=False)
        lines = Line3DCollection([],colors=colors,alpha=.55,linewidths=.65)
        ax.add_collection3d(lines,autolim=False)
        a=run["snapshots"][0]
        pts=ax.scatter(a[-1,:,0],a[-1,:,1],np.ones(len(colors)),
                       c=colors,s=12,depthshade=False)
        title=fig.text((k+.5)/3,.925,"",ha="center",va="top",
                       fontsize=11.5,weight="bold",color=ink)
        panels.append((run,lines,pts,title))
    frames = []
    for i,n in enumerate(steps):
        tau = n*DT
        header.set_text(f"Full training interval  ·  τ = {tau:,.0f} / {END}")
        progress.set_width(max(.001,.968*tau/END))
        for run,lines,pts,title in panels:
            a=run["snapshots"][i]
            lines.set_segments([np.c_[a[:,j],z] for j in range(a.shape[1])])
            pts._offsets3d=(a[-1,:,0],a[-1,:,1],np.ones(a.shape[1]))
            title.set_text(f'σ = {run["sigma"]:g}   |   MSE {run["losses"][i]:.2e}')
        fig.canvas.draw()
        frame=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy())
        frames.append(frame.quantize(colors=256,method=Image.Quantize.MEDIANCUT))
        if i%80==0:
            print("Rendered frame",i,flush=True)
    plt.close(fig)
    # GIF timestamps are quantized to centiseconds. Include a final-frame hold
    # while retaining exactly 11 seconds of total playback per loop.
    total_frames=len(frames)+HOLD_FRAMES
    ds=[10*(round((i+1)*DURATION_MS/10/total_frames)
            -round(i*DURATION_MS/10/total_frames)) for i in range(total_frames)]
    durations=ds[:len(frames)-1]+[sum(ds[len(frames)-1:])]
    assert sum(durations)==DURATION_MS
    out=ROOT/"animations"/"resnet_full_training_preview_11s.gif"
    out.parent.mkdir(exist_ok=True)
    frames[0].save(out,save_all=True,append_images=frames[1:],duration=durations,
                   loop=0,optimize=True)
    with Image.open(out) as im:
        actual=0
        for i in range(im.n_frames):
            im.seek(i)
            actual += im.info.get("duration",0)
        assert actual==DURATION_MS,(actual,DURATION_MS)
        nframes=im.n_frames
    summary=dict(seed=0,lr=LR,scaled_time_end=END,snapshot_stride_updates=STRIDE,
                 recorded_snapshots=len(steps),displayed_updates=steps.tolist(),
                 duration_ms=DURATION_MS,encoded_frames=nframes,
                 final_hold_ms=durations[-1],synchronized=True,
                 runs=[dict(sigma=r["sigma"],final_mse=float(r["losses"][-1]))
                       for r in runs])
    (ROOT/"results").mkdir(exist_ok=True)
    (ROOT/"results"/"animation_summary.json").write_text(
        json.dumps(summary,indent=2)+"\n")
    print("Verified GIF duration:",actual,"ms;",nframes,"encoded frames",flush=True)

if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs=list(pool.map(train,SIGMAS))
    render(runs)
