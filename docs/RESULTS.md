# Detailed benchmark

Each positive condition is measured on four distinct held-out tracks. Values show correct retrievals, not votes.

| Condition | Fourier/hash | Fourier/vector | Neural/hash | Neural/vector |
|---|---:|---:|---:|---:|
| clean | 4/4 | 4/4 | 3/4 | 4/4 |
| gain | 4/4 | 4/4 | 3/4 | 4/4 |
| noise8dB | 4/4 | 4/4 | 3/4 | 4/4 |
| pitch0.4pct | 4/4 | 4/4 | 4/4 | 4/4 |
| speed0.3pct | 4/4 | 4/4 | 4/4 | 4/4 |

Fourier vector lookup yielded a mean of 741.75 aligned votes per pitch-shifted query versus 112.25 for Fourier exact hashing (about 6.61×). Query counts and feature density differ across feature families, so Fourier and neural raw vote totals are not directly comparable.

Median search excludes extraction and includes temporal voting. All five negative controls were rejected in all four conditions. These limited synthetic tests do not establish a commercial service comparison.
