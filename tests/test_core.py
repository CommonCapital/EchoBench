import tempfile,unittest
from pathlib import Path
import numpy as np
from echobench.data import synth
from echobench.neural import Encoder,train,WINDOW
from echobench.fingerprint import fingerprint
from echobench.retrieval import Index

class TestCore(unittest.TestCase):
    def test_training_and_save(self):
        e,loss=train([synth(91,seconds=3),synth(92,seconds=3)],steps=3,batch=4)
        self.assertTrue(np.isfinite(loss).all())
        self.assertFalse(np.array_equal(e.params["filters"],Encoder().params["filters"]))
        x=synth(93,seconds=2)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"weights.npz"
            e.save(path)
            np.testing.assert_allclose(e.fingerprint(x).vectors,Encoder.load(path).fingerprint(x).vectors)

    def test_all_retrievers(self):
        x=synth(52,seconds=4)
        for neural in [False,True]:
            extractor=Encoder().fingerprint if neural else fingerprint
            for mode in ["hash","vector"]:
                idx=Index(mode,neural)
                try:
                    idx.add(extractor(x),"ref")
                    r=idx.query(extractor(x))
                    self.assertIsNotNone(r)
                    self.assertEqual(r.title,"ref")
                    self.assertIsNone(idx.query(extractor(np.zeros(20000))))
                finally:idx.close()
