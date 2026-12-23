from collections import defaultdict
import time
import numpy as np
from qdrant_client import QdrantClient, models
from .fingerprint import SCALE
from .engine import resolve_votes

class Index:
    """One common temporal decision rule; exact hash or Qdrant vector index."""
    def __init__(self, mode, neural=False, radius=None):
        self.mode=mode; self.neural=neural
        self.radius=radius if radius is not None else (.48 if neural else 2.)
        self.titles={};self.table=defaultdict(list); self.count=0
        # fixed, untrained random hyperplanes; 12 bit single-table LSH
        self.proj=np.random.default_rng(73).normal(size=(32,12)).astype("f")
        if mode=="vector":
            self.client=QdrantClient(":memory:")
            self.client.create_collection("pairs",vectors_config=models.VectorParams(
                size=32 if neural else 3,distance=models.Distance.EUCLID))
    def key(self,v):
        if self.neural:
            return tuple((v@self.proj>=0).tolist())
        return tuple(np.rint(v*SCALE).astype(int))
    def add(self,features,track):
        self.titles[track]=track
        if self.mode=="hash":
            for v,t in zip(features.vectors,features.frames):
                self.table[self.key(v)].append((track,int(t)))
        else:
            for s in range(0,len(features.frames),512):
                v=features.vectors[s:s+512]; t=features.frames[s:s+512]
                self.client.upsert("pairs",points=[models.PointStruct(id=self.count+i,
                   vector=a.tolist(),payload={"track":track,"frame":int(b)}) for i,(a,b) in enumerate(zip(v,t))])
                self.count+=len(t)
    def query(self,lm):
        votes=defaultdict(set)
        def vote(i,track,anchor):
            off=anchor-int(lm.frames[i])
            # Neural windows advance 4 STFT frames; tolerate half-stride rounding.
            tol=2 if self.neural else 1
            for d in range(-tol,tol+1):
                votes[track,off+d].add(i)
        if self.mode=="hash":
            for i,v in enumerate(lm.vectors):
                for t,a in self.table.get(self.key(v),[]):
                    vote(i,t,a)
        else:
            for s in range(0,len(lm.frames),128):
                batch=[models.QueryRequest(query=v.tolist(),limit=24,with_payload=True) for v in lm.vectors[s:s+128]]
                for i,response in enumerate(self.client.query_batch_points("pairs",requests=batch),s):
                    for h in response.points:
                        if h.score<=self.radius:
                            vote(i,h.payload["track"],h.payload["frame"])
        return resolve_votes(votes,self.titles,lm,min_votes=5 if self.neural else 12,
                             min_fraction=.15 if self.neural else .045,min_span=.65)
    def close(self):
        if self.mode=="vector": self.client.close()
