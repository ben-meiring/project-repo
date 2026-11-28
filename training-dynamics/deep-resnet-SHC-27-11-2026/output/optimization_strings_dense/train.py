import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,json,time,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
O=Path(__file__).resolve().parent;ROOT=O.parent;BASE=ROOT/'classification_2d'
def unpack(a):return a[:128].reshape(2,64),a[128:192],a[192:320].reshape(64,2),a[320:]
def initialize(seed,scale):
 rng=np.random.default_rng(seed);p=np.zeros((64,322));p[:,:128]=scale*rng.normal(size=(64,128))/np.sqrt(2);p[:,192:320]=scale*rng.normal(size=(64,128))*.02;return p
def rollout(x,p):
 hs=[x.copy()]
 for a in p:
  A,b,B,c=unpack(a);x=x+(np.tanh(x@A+b)@B+c)/64;hs.append(x.copy())
 return np.array(hs)
def jacobian(x,p):
 h=x.copy();hs=[];acts=[]
 for a in p:
  A,b,B,c=unpack(a);u=np.tanh(h@A+b);hs.append(h);acts.append(u);h=h+(u@B+c)/64
 G=np.broadcast_to(np.eye(2),(len(x),2,2)).copy();blocks=[None]*64
 for l in range(63,-1,-1):
  A,b,B,c=unpack(p[l]);u=acts[l];dd=(G@B.T)*(1-u*u)[:,None,:]/64
  da=np.einsum('ni,nom->noim',hs[l],dd).reshape(len(x),2,-1);db=np.einsum('nm,nod->nomd',u,G).reshape(len(x),2,-1)/64
  blocks[l]=np.concatenate([da,dd,db,G/64],axis=-1);G=G+dd@A.T
 return h,np.concatenate(blocks,axis=-1).reshape(2*len(x),-1)
def diagnostics(x,p0,p):
 h0,J0=jacobian(x,p0);hf,Jf=jacobian(x,p);G0=J0@J0.T;Gf=Jf@Jf.T;linear=h0+(J0@(p-p0).ravel()).reshape(h0.shape)
 def features(pp):return np.concatenate([np.tanh(x@unpack(a)[0]+unpack(a)[1]) for a in pp],axis=1)
 f0=features(p0);ff=features(p);f0c=f0-f0.mean(0);ffc=ff-ff.mean(0);F0=f0c@f0c.T;Ff=ffc@ffc.T
 norm=lambda a:np.linalg.norm(a)
 return {'A_relative_weight_change':float(norm(p[:,:128]-p0[:,:128])/norm(p0[:,:128])),'fixed_probe_feature_relative_change':float(norm(ff-f0)/norm(f0)),'fixed_probe_feature_Gram_shape_change':float(norm(Ff/norm(Ff)-F0/norm(F0))),'NTK_relative_change':float(norm(Gf-G0)/norm(G0)),'NTK_shape_change':float(norm(Gf/norm(Gf)-G0/norm(G0))),'initial_tangent_prediction_relative_error':float(norm(hf-linear)/norm(hf-h0))},G0,Gf
def train(job):
 name,seed,regime=job;out=O/regime;out.mkdir(parents=True,exist_ok=True);path=out/f'{name}_seed_{seed}.npz'
 if path.exists():return json.loads(path.with_suffix('.json').read_text())
 d=np.load(BASE/f'{name}.npz');x=d['inputs'];y=d['labels'];xt=d['test_inputs'];yt=d['test_labels'];target=np.c_[1.5*y,np.zeros(len(y))];scale=1. if regime=='standard' else .1;p0=initialize(seed,scale);p=p0.copy()
 m=np.zeros_like(p);v=m.copy();best=np.inf;history=[];snapshots=[];snap_steps=[];snapshot_losses=[];tic=time.time()
 for step in range(15000):
  h=x.copy();cache=[]
  for a in p:
   A,b,B,c=unpack(a);u=np.tanh(h@A+b);cache.append((h,u));h=h+(u@B+c)/64
  err=h-target;loss=np.mean(err**2);history.append(loss)
  if (step<=1000 and step%2==0) or (1000<step<=4000 and step%10==0) or (step>4000 and step%50==0) or step==14999:
   snapshots.append(rollout(x,p));snap_steps.append(step);snapshot_losses.append(loss)
  if loss<best:best=loss;bp=p.copy()
  if step%5000==0:print(regime,name,seed,step,loss,round(time.time()-tic),flush=True)
  if best<1e-7:break
  grad=np.empty_like(p);dh=2*err/err.size
  for l in range(63,-1,-1):
   A,b,B,c=unpack(p[l]);hh,u=cache[l];dv=dh/64;da=(dv@B.T)*(1-u*u);grad[l]=np.r_[(hh.T@da).ravel(),da.sum(0),(u.T@dv).ravel(),dv.sum(0)];dh=dh+da@A.T
  m=.9*m+.1*grad;v=.999*v+.001*grad*grad;rate=.001 if step<8000 else .0002;p-=rate*(m/(1-.9**(step+1)))/(np.sqrt(v/(1-.999**(step+1)))+1e-8)
 p=bp;h=rollout(x,p);ht=rollout(xt,p);diag,G0,Gf=diagnostics(x,p0,p)
 r={'regime':regime,'dataset':name,'seed':seed,'initialization_scale':scale,'steps':len(history),'train_mse':float(np.mean((h[-1]-target)**2)),'train_accuracy':float(np.mean(np.where(h[-1,:,0]>=0,1,-1)==y)),'test_mse':float(np.mean((ht[-1]-np.c_[1.5*yt,np.zeros(len(yt))])**2)),'test_accuracy':float(np.mean(np.where(ht[-1,:,0]>=0,1,-1)==yt)),'feature_learning':diag,'seconds':time.time()-tic}
 assert abs(r['train_mse']-best)<1e-12
 np.savez_compressed(path,snapshots=snapshots,snapshot_steps=snap_steps,snapshot_losses=snapshot_losses,params=p,initial_params=p0,states=h,test_states=ht,inputs=x,labels=y,test_inputs=xt,test_labels=yt,loss=history,initial_NTK=G0,final_NTK=Gf);path.with_suffix('.json').write_text(json.dumps(r,indent=2));print('DONE',regime,name,seed,r['train_mse'],diag,flush=True);return r
def reference(job):
 name,seed=job;out=O/'standard';out.mkdir(parents=True,exist_ok=True);path=out/f'{name}_seed_{seed}.npz'
 if path.exists():return json.loads(path.with_suffix('.json').read_text())
 d=np.load(ROOT/'centroid_ensemble'/f'{name}_seed_{seed}.npz');p0=initialize(seed,1.);diag,G0,Gf=diagnostics(d['inputs'],p0,d['params']);r=json.loads((ROOT/'centroid_ensemble'/f'{name}_seed_{seed}.json').read_text());r.update(regime='standard',initialization_scale=1.,feature_learning=diag)
 np.savez_compressed(path,**{k:d[k] for k in d.files},initial_params=p0,initial_NTK=G0,final_NTK=Gf);path.with_suffix('.json').write_text(json.dumps(r,indent=2));return r

if __name__=="__main__":
 with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(train,[(n,0,"standard") for n in ["blobs","crescents"]]))
