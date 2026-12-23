"""Train from random init and evaluate four systems on disjoint track seeds."""
import argparse,json,time,platform
from pathlib import Path
from importlib.metadata import version
import numpy as np
from scipy.signal import resample_poly
from .data import synth
from .fingerprint import fingerprint,RATE
from .neural import train,Encoder
from .retrieval import Index

def training(out,steps):
    tracks=[synth(i,seconds=12) for i in range(100,140)]
    model,loss=train(tracks,steps=steps)
    model.save(out/"encoder.npz")
    (out/"training.json").write_text(json.dumps({"seed":42,"train_seeds":list(range(100,140)),
       "steps":steps,"batch":24,"parameters":sum(v.size for v in model.params.values()),
       "loss":loss},indent=2))
    return model

def evaluation(model,out):
    seeds=range(200,206)
    tracks={str(s):synth(s,seconds=10) for s in seeds}
    queries=[]; rng=np.random.default_rng(93)
    for seed in [200,201,202,203]:
        x=tracks[str(seed)]; start=2*RATE+73; end=start+4*RATE
        clip=x[start:end]
        noise=rng.normal(size=len(clip)); noise*=np.sqrt(np.mean(clip**2)/np.mean(noise**2))/10**(.4)
        variants={"clean":clip,"gain":clip*.17,"noise8dB":clip+noise,
                  "pitch0.4pct":synth(seed,seconds=10,pitch=1.004)[start:end],
                  "speed0.3pct":resample_poly(clip,1000,1003)}
        queries.extend((kind,str(seed),a,start/RATE) for kind,a in variants.items())
    queries.extend(("unknown",None,synth(s,seconds=10)[RATE:5*RATE],None) for s in [300,301,302,303])
    queries.append(("silence",None,np.zeros(RATE*4),None))
    results={}
    for neural in [False,True]:
        extractor=model.fingerprint if neural else fingerprint
        ref={k:extractor(x) for k,x in tracks.items()}
        prepared=[]
        for kind,truth,a,offset in queries:
            t=time.perf_counter(); f=extractor(a)
            prepared.append((kind,truth,f,offset,(time.perf_counter()-t)*1000))
        for mode in ["hash","vector"]:
            tag=("neural" if neural else "fourier")+"_"+mode
            index=Index(mode,neural)
            try:
                for k,f in ref.items(): index.add(f,k)
                records=[]
                for kind,truth,f,offset,feature_ms in prepared:
                    t=time.perf_counter(); found=index.query(f); elapsed=(time.perf_counter()-t)*1000
                    records.append({"condition":kind,"truth":truth,"predicted":found.title if found else None,
                                    "offset_error_seconds":abs(found.offset_seconds-offset) if found and truth==found.title else None,
                                    "votes":found.votes if found else 0,"matched_fraction":found.matched_fraction if found else 0,
                                    "feature_ms":feature_ms,"search_ms":elapsed})
                positives=[r for r in records if r["truth"] is not None]; negatives=[r for r in records if r["truth"] is None]
                results[tag]={"known_correct":sum(r["predicted"]==r["truth"] for r in positives),"known_total":len(positives),
                              "negative_rejected":sum(r["predicted"] is None for r in negatives),"negative_total":len(negatives),
                              "median_search_ms":float(np.median([r["search_ms"] for r in records])),
                              "indexed_features":sum(len(f.frames) for f in ref.values()),"records":records}
                print(tag, {k:v for k,v in results[tag].items() if k!="records"},flush=True)
            finally: index.close()
    report={"test_seeds":list(seeds),"unknown_seeds":[300,301,302,303],
            "environment":{"python":platform.python_version(),"numpy":np.__version__,"qdrant":version("qdrant-client")},
            "results":results}
    (out/"comparison.json").write_text(json.dumps(report,indent=2))
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("action",choices=["train","evaluate","all"])
    p.add_argument("--out",type=Path,default=Path("artifacts"));p.add_argument("--steps",type=int,default=150)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.action in ["train","all"]:
        model=training(a.out,a.steps)
        print("Training complete",flush=True)
    else: model=Encoder.load(a.out/"encoder.npz")
    if a.action in ["evaluate","all"]:evaluation(model,a.out)

if __name__=="__main__":main()
