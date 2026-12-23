# EchoBench

**Fourier vs. learned audio fingerprints — exact hashing vs. vector retrieval**

# EchoBench

EchoBench is a separate, MIT-licensed research extension of the first [SpectralMatch](https://github.com/CommonCapital/SpectralMatch) project. It compares four audio-recognition systems in a controlled factorial experiment. The neural encoder is trained entirely from random initialization in NumPy; it uses raw time-domain waveform patches and does not use a Fourier transform or pretrained weights.


![Four-way experimental architecture](docs/images/architecture.png)

## Results

All systems indexed the same six held-out synthetic reference tracks, then processed the same 20 known queries and five negative controls.

| System | Correct known | Negative controls rejected | Median search (ms) | Indexed features |
| --- | ---: | ---: | ---: | ---: |
| Fourier + exact hash | 20/20 | 5/5 | 2.07 | 12,347 |
| Fourier + Qdrant | 20/20 | 5/5 | 1149.44 | 12,347 |
| Neural + exact binary hash | 17/20 | 5/5 | 0.13 | 618 |
| Neural + Qdrant | 20/20 | 5/5 | 14.10 | 618 |

![Measured identification accuracy and local retrieval latency](docs/images/comparison.png)

In this synthetic experiment, neural + Qdrant recovered the three queries missed by neural + exact binary hashing. Both Fourier methods also identified every known query. Neural + Qdrant used fewer indexing units than Fourier + Qdrant and searched faster in this small local test. These results do **not** demonstrate better accuracy than Fourier, nor superiority over the commercial Shazam service. Different feature densities, hash quantization and decision thresholds affect the trade-off; local Qdrant search is exact nearest-neighbor search, not server HNSW.

See [per-condition results](docs/RESULTS.md) for the full comparison.

## Neural network

The encoder learns a time-domain filterbank and dense projection with **10,784 trainable parameters**. A 0.51-second mono waveform is normalized, sliced into overlapping 128-sample patches, projected by 48 learned filters, and pooled as squared activation energy in three temporal groups. A dense layer maps the log energies to a normalized 32-D embedding. Both filters and projection are updated by manually implemented backpropagation and Adam.

Training: symmetric in-batch contrastive loss (InfoNCE), two independently augmented crops of the same region as positive pairs, remaining batch examples as negatives. The training corpus comprises 40 procedural synthetic audio tracks with seeds 100–139. Train seed 42, 150 updates of 24 pairs; evaluation tracks use seeds 200–205 and unknown tracks 300–303. The initial 20-step mean loss was 0.496 and the final 20-step mean was 0.031. Train loss is not test accuracy. The final checkpoint is included as `artifacts/encoder.npz`.

![Actual contrastive training loss](docs/images/training_loss.png)

### Four retrieval modes

- **Fourier + hash:** integer (frequency, frequency, time difference) tuple lookup.
- **Fourier + vector:** same paired landmarks as scaled 3-D vectors in Qdrant.
- **Neural + hash:** exact lookup of a 12-bit random-hyperplane LSH code derived from each trained embedding. This is approximate in embedding space but only identical hash keys are retrieved; no multiprobe search.
- **Neural + vector:** 32-D embeddings in Qdrant, Euclidean nearest-neighbor lookup.

All systems perform temporal offset consensus and threshold-based rejection. Neural features are much sparser, so their minimum vote and coverage thresholds differ from Fourier; both retrieval methods within each feature family share thresholds. Radius and hash length are disclosed prototype defaults, not independently calibrated. The scores are not directly comparable across the two feature families.

## Install

Python 3.10+, FFmpeg on PATH for audio-file identification, CPU only.

```bash
python -m venv .venv
source .venv/bin/activate
# On Windows: .venv\Scripts\Activate.ps1
pip install -e .
```

## Reproduce the experiment

```bash
# Re-train the network from scratch and evaluate all four systems
OPENBLAS_NUM_THREADS=1 echobench all --out reproduction --steps 150

# Or evaluate the bundled model
echobench evaluate --out artifacts

# Run unit and retrieval integration tests
python -m unittest discover -s tests -v
```

The training and evaluation modules emit NPZ weights, per-step loss, per-query results, and timing data. Use a separate output folder to preserve the committed results. Use PowerShell `$env:OPENBLAS_NUM_THREADS="1"` on Windows.

### Identify an audio clip

```bash
echobench-identify recording.wav song1.wav song2.mp3 --features neural --retrieval vector
echobench-identify recording.wav song1.wav song2.mp3 --features fourier --retrieval hash
```

These commands build an in-memory reference index then identify the query. Input tracks must be authorized for your use. The model is synthetic-trained and not validated on commercial music.

### Regenerate figures

```bash
pip install -e ".[plots]"
python benchmarks/plot.py
```

## Experimental limitations

This is a small synthetic experiment (four known track identities, five alterations each, plus four unrelated tracks and silence). Training and test seeds are disjoint, but the same procedural generator creates both, so this is not real-world generalization evidence. Fixed thresholds and LSH length affect results; a broader corpus and distinct calibration set are required. No test of commercial Shazam, large-scale ANN, phone microphone recordings, or production throughput was performed. Timings measure local search and voting, excluding feature extraction and decoding, and are not a production comparison. All raw benchmark records and feature-extraction timing are in [comparison.json](artifacts/comparison.json).

## Files
- `echobench/neural.py` — NumPy neural encoder, gradient calculations, Adam.
- `echobench/fingerprint.py` — classical Fourier landmark extractor from the first project.
- `echobench/retrieval.py` — hash and Qdrant retrieval.
- `echobench/experiment.py` — training and held-out experiment.
- `artifacts/encoder.npz` — trained model weights.
- `artifacts/training.json` — actual loss history.
- `artifacts/comparison.json` — results and timing.

MIT licensed. Independent project, not associated with Shazam or Apple. The classical landmark method is inspired by Avery Wang, *An Industrial-Strength Audio Search Algorithm* (ISMIR 2003); no proprietary code or recordings are included.
# EchoBench
