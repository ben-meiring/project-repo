from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,PillowWriter
from mpl_toolkits.mplot3d.art3d import Line3DCollection
O=Path(__file__).resolve().parent
names=['blobs','crescents'];ds=[np.load(O/'standard'/f'{n}_seed_0.npz') for n in names]
fig=plt.figure(figsize=(11,6.8),dpi=95);rec=[];cols=['#638fa9','#ad819f'];z=np.arange(65)/64
for k,(name,d) in enumerate(zip(names,ds)):
 h=d['snapshots'];ids=(d['labels']>0).astype(int)
 old=np.load(O.parent/'regime_ensemble/standard'/f'{name}_seed_0.npz')
 assert np.max(abs(d['params']-old['params']))<1e-10
 ax=fig.add_subplot(1,2,k+1,projection='3d');low=h.min(axis=(0,1,2))-.15;high=h.max(axis=(0,1,2))+.15
 ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),zlim=(0,1),xlabel='$h_1$',ylabel='$h_2$',zlabel='Network depth');ax.view_init(23,-58);ax.set_box_aspect((1,1,1.3))
 ax.scatter([-1.5,1.5],[0,0],[1,1],c=cols,marker='*',s=100,depthshade=False)
 for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:axis.pane.set_facecolor((.97,.98,.99,1));axis._axinfo['grid']['color']=(.8,.85,.9,.25)
 lines=Line3DCollection([],colors=[cols[c] for c in ids],alpha=.55,linewidths=.85);ax.add_collection3d(lines,autolim=False)
 pts=ax.scatter(h[0,-1,:,0],h[0,-1,:,1],np.ones(len(ids)),c=[cols[c] for c in ids],s=12,depthshade=False)
 rec.append((ax,lines,pts,h,name,d))
title=fig.suptitle('',fontsize=15);fig.text(.5,.035,'Seed 0 · standard initialization · all 64 sample strings, all 65 layer states\nAnimation time = optimization steps; vertical axis = network depth · dense training snapshots · playback follows trajectory change',ha='center',fontsize=10);fig.subplots_adjust(left=.01,right=.97,bottom=.15,top=.86,wspace=.02)
def update(i):
 for ax,lines,pts,h,name,d in rec:
  a=h[i];lines.set_segments([np.c_[a[:,j],z] for j in range(a.shape[1])]);pts._offsets3d=(a[-1,:,0],a[-1,:,1],np.ones(a.shape[1]));ax.set_title(f'{name.capitalize()} · training MSE {d["snapshot_losses"][i]:.2e}',fontsize=12)
 title.set_text(f'Strings evolving during optimization · update {ds[0]["snapshot_steps"][i]:,}')

# Cut once both clouds' full strings are within 0.06 RMS hidden units of final strings.
remaining=np.maximum.reduce([np.sqrt(np.mean(np.sum((d['snapshots']-d['snapshots'][-1])**2,axis=-1),axis=(1,2))) for d in ds])
cut=int(np.flatnonzero(np.maximum.accumulate(remaining[::-1])[::-1]<=.06)[0])
# Allocate equal screen time to equal geometric change, using genuine training iterates.
movement=np.sqrt(np.mean([np.mean(np.sum(np.diff(d['snapshots'][:cut+1],axis=0)**2,axis=-1),axis=(1,2)) for d in ds],axis=0))
arc=np.r_[0,np.cumsum(movement)]
indices=np.unique(np.rint(np.interp(np.linspace(0,arc[-1],135),arc,np.arange(cut+1))).astype(int))
from PIL import Image
frames=[]
for i in indices:
 update(i);fig.canvas.draw();frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()))
durations=[40]*len(frames);durations[-1]=200
frames[0].save(O/'optimization_strings_smooth.gif',save_all=True,append_images=frames[1:],duration=durations,loop=0,optimize=False)
update(cut);fig.savefig(O/'preview.png',dpi=100)
import json
report={'cutoff_update':int(ds[0]['snapshot_steps'][cut]),'frames':len(frames),'duration_seconds':sum(durations)/1000,'displayed_updates':ds[0]['snapshot_steps'][indices].tolist(),'remaining_RMS_at_cutoff':float(remaining[cut]),'criterion':'Both datasets remain within 0.06 RMS hidden-coordinate units of final strings; playback approximately uniform in trajectory arc length.'}
(O/'timing.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
