import numpy as np
from .fingerprint import RATE

def synth(seed, seconds=15, pitch=1.0):
    rng = np.random.default_rng(seed)
    x = np.zeros(seconds*RATE, dtype=np.float32)
    # Distinct, deterministic sequences of randomized notes/chords.
    for start in np.arange(0, seconds-0.3, 0.21):
        dur = rng.uniform(.17,.46)
        t = np.arange(int(dur*RATE))/RATE
        env = np.minimum(t/.025,1)*np.exp(-t/(dur*.55))*np.minimum((dur-t)/.03,1)
        frequencies = rng.choice(np.arange(150, 2300, 17),size=3,replace=False)
        signal = sum(np.sin(2*np.pi*f*pitch*t+rng.uniform(0,6.28)) +
                     .35*np.sin(2*np.pi*f*pitch*2*t) for f in frequencies)
        i = int(start*RATE)
        n = min(len(t),len(x)-i)
        x[i:i+n] += (env*signal)[:n]
    return x/max(np.max(np.abs(x)),1e-8)

