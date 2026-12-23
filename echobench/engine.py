"""Shared temporal voting rule, derived from the first project."""
from dataclasses import dataclass
import numpy as np
from .fingerprint import HOP, RATE

@dataclass(frozen=True)
class Result:
    track_id: str
    title: str
    offset_seconds: float
    votes: int
    matched_fraction: float
    aligned_span_seconds: float
    runner_up_votes: int

def resolve_votes(votes, titles, lm, min_votes=12, min_fraction=0.045, min_span=0.65):
    """Shared temporal consensus for both retrieval methods."""
    if not votes:
        return None
    per_track = {}
    for (track, offset), indices in votes.items():
        rank = (len(indices), -abs(offset))
        if track not in per_track or rank > per_track[track][0]:
            per_track[track] = (rank, offset, indices)
    ranking = sorted(per_track.items(), key=lambda entry: entry[1][0], reverse=True)
    track, (_, offset, indices) = ranking[0]
    n = len(indices)
    fraction = n / len(lm.frames)
    span = float(np.ptp(lm.frames[list(indices)]))*HOP/RATE
    runner = ranking[1][1][0][0] if len(ranking)>1 else 0
    if n < min_votes or fraction < min_fraction or span < min_span or n < 1.3*runner:
        return None
    return Result(track, titles[track], offset*HOP/RATE, n, fraction, span, runner)
