import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import sys,numpy as np
from pathlib import Path
O=Path(__file__).resolve().parent
ROOT=O.parent
sys.path.insert(0,str(ROOT/'output/optimization_strings_dense'));from train import initialize,unpack
d=np.load(ROOT/'output/classification_2d/crescents.npz');x=d['inputs'];y=d['labels'];target=np.c_[1.5*y,np.zeros(len(y))]
print('dataset',x.shape,flush=True)
eta=float(sys.argv[1]); nsteps=int(round(350/eta))+1
p=initialize(0,1.);losses=[]
for step in range(nsteps):
 h=x.copy();cache=[]
 for a in p:
  A,b,B,c=unpack(a);u=np.tanh(h@A+b);cache.append((h,u));h=h+(u@B+c)/64
 err=h-target;losses.append(np.mean(err**2,axis=1))
 grad=np.empty_like(p);dh=2*err/err.size
 for l in range(63,-1,-1):
  A,b,B,c=unpack(p[l]);hh,u=cache[l];dv=dh/64;da=(dv@B.T)*(1-u*u);grad[l]=np.r_[(hh.T@da).ravel(),da.sum(0),(u.T@dv).ravel(),dv.sum(0)];dh=dh+da@A.T
 p-=eta*grad
 if step%max(1,int(50/eta))==0:print(eta,step, np.mean(losses[-1]),flush=True)
np.savez(O/f'gd_{eta}.npz',losses=np.array(losses),eta=eta)
