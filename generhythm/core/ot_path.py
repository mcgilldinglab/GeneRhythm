"""Viterbi maximum-probability path through per-time clusters (real-time clustering inputs).

Core reference implementation for GeneRhythm."""
import numpy as np


def maximum_probability_path(times, nodes_by_time, transitions):
    first = nodes_by_time[times[0]]
    scores = np.log(np.asarray([row['mass'] for row in first]) + 1e-300)
    backpointers = []
    for source, target in zip(times[:-1], times[1:]):
        probability = transitions[(source, target)]
        candidates = scores[:, None] + np.log(probability + 1e-300)
        previous = np.argmax(candidates, axis=0)
        scores = candidates[previous, np.arange(probability.shape[1])]
        backpointers.append(previous)
    terminal = int(np.argmax(scores))
    indices = [terminal]
    for previous in reversed(backpointers):
        terminal = int(previous[terminal])
        indices.append(terminal)
    indices.reverse()
    return indices, [float(transitions[(times[i], times[i + 1])][indices[i], indices[i + 1]]) for i in range(len(times) - 1)]
