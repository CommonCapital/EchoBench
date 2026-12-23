"""Compare a query against audio files you own, in any of the four modes."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from .fingerprint import fingerprint,read_audio
from .neural import Encoder
from .retrieval import Index

def main():
    p=argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("references",nargs="+")
    p.add_argument("--features",choices=["fourier","neural"],default="fourier")
    p.add_argument("--retrieval",choices=["hash","vector"],default="vector")
    p.add_argument("--weights",type=Path,default=Path("artifacts/encoder.npz"))
    args=p.parse_args()
    neural=args.features=="neural"
    extractor=Encoder.load(args.weights).fingerprint if neural else fingerprint
    idx=Index(args.retrieval,neural)
    try:
        for f in args.references:
            idx.add(extractor(read_audio(f)),str(Path(f).resolve()))
        r=idx.query(extractor(read_audio(args.query)))
        print(json.dumps(asdict(r) if r else {"match":None},indent=2))
    finally:idx.close()

if __name__=="__main__":main()
