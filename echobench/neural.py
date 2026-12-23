"""Raw waveform contrastive encoder; all trainable parameters are random init.
NumPy-only forward/backward/Adam, with no FFT or pretrained weights.
"""
from pathlib import Path
import numpy as np
from .fingerprint import Landmarks, HOP
WINDOW=22*HOP
STRIDE=4*HOP
PATCH=128
PATCH_HOP=64
FILTERS=48
DIM=32

class Encoder:
    def __init__(self, seed=42):
        r=np.random.default_rng(seed)
        self.params={
            "filters":(r.normal(size=(PATCH,FILTERS))/np.sqrt(PATCH)).astype("f"),
            "dense":(r.normal(size=(3*FILTERS,DIM))/np.sqrt(3*FILTERS)).astype("f"),
            "bias":np.zeros(DIM,"f")}
    def forward(self, x, cache=False):
        x=np.asarray(x,dtype="f")
        x=x-x.mean(axis=1,keepdims=True)
        x=x/(np.sqrt((x*x).mean(axis=1,keepdims=True))+1e-6)
        patches=np.lib.stride_tricks.sliding_window_view(x,PATCH,axis=1)[:,::PATCH_HOP,:]
        p=np.ascontiguousarray(patches[:,:87]).reshape(-1,PATCH)
        h=(p@self.params["filters"]).reshape(len(x),3,29,FILTERS)
        energy=(h*h).mean(axis=2)
        feature=np.log1p(energy).reshape(len(x),-1)
        z=feature@self.params["dense"]+self.params["bias"]
        norm=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-7)
        u=z/norm
        return (u,(p,h,energy,feature,norm,u)) if cache else u
    def backward(self, grad, state):
        p,h,energy,feature,norm,u=state
        dz=(grad-u*(grad*u).sum(axis=1,keepdims=True))/norm
        df=(dz@self.params["dense"].T).reshape(energy.shape)/(1+energy)
        dh=(2*h*df[:,:,None,:]/29).reshape(-1,FILTERS)
        return {"filters":p.T@dh,"dense":feature.T@dz,"bias":dz.sum(axis=0)}
    def save(self,path):
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,**self.params)
    @classmethod
    def load(cls,path):
        e=cls()
        with np.load(path,allow_pickle=False) as f:
            for k,v in e.params.items():
                a=f[k]
                if a.shape!=v.shape or not np.all(np.isfinite(a)):
                    raise ValueError("Invalid model weights: "+k)
                e.params[k]=a.astype("f")
        return e
    def fingerprint(self,x):
        x=np.asarray(x,dtype="f")
        if len(x)<WINDOW or np.max(np.abs(x))<1e-7:
            return Landmarks(np.empty((0,DIM),"f"),np.empty(0,np.int32))
        windows=np.lib.stride_tricks.sliding_window_view(x,WINDOW)[::STRIDE]
        keep=np.flatnonzero(np.sqrt((windows*windows).mean(axis=1))>1e-5)
        vectors=np.concatenate([self.forward(windows[keep[i:i+64]]) for i in range(0,len(keep),64)]) if len(keep) else np.empty((0,DIM),"f")
        return Landmarks(vectors, (keep*(STRIDE//HOP)).astype(np.int32))

def train(tracks, steps=150, batch=24, seed=42):
    """Symmetric InfoNCE, Adam; pair two corrupted crops of the same time region."""
    e=Encoder(seed)
    rng=np.random.default_rng(seed+1)
    m={k:np.zeros_like(v) for k,v in e.params.items()}
    v={k:np.zeros_like(w) for k,w in e.params.items()}
    losses=[]
    for step in range(1,steps+1):
        aa,bb=[],[]
        for _ in range(batch):
            x=tracks[rng.integers(len(tracks))]
            pos=int(rng.integers(256,len(x)-WINDOW-256))
            def view():
                shift=int(rng.integers(-256,257))
                clip=x[pos+shift:pos+shift+WINDOW].copy()
                noise=rng.normal(size=WINDOW).astype("f")
                snr=rng.uniform(7,25)
                clip+=noise*(np.sqrt(np.mean(clip*clip))/10**(snr/20))
                return clip*rng.uniform(.2,1.5)
            aa.append(view());bb.append(view())
        a,ca=e.forward(np.asarray(aa),True)
        b,cb=e.forward(np.asarray(bb),True)
        temp=.1
        logits=a@b.T/temp
        def softmax(z):
            z=z-z.max(axis=1,keepdims=True)
            exp=np.exp(z)
            return exp/exp.sum(axis=1,keepdims=True)
        p=softmax(logits); q=softmax(logits.T)
        loss=-.5*(np.log(np.diag(p)+1e-12).mean()+np.log(np.diag(q)+1e-12).mean())
        losses.append(float(loss))
        g=(p+q.T-2*np.eye(batch,dtype="f"))/(2*batch*temp)
        ga=e.backward(g@b,ca); gb=e.backward(g.T@a,cb)
        for k in e.params:
            grad=ga[k]+gb[k]
            m[k]=.9*m[k]+.1*grad
            v[k]=.999*v[k]+.001*grad*grad
            e.params[k]-=.002*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
    return e, losses
