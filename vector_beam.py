"""NumPy label expansion without graph copies or changes to the RNG stream.

Arithmetic uses float64, separate operations, and stable selection. ESA's
float32 arrival calculations are deliberately left to the exact evaluator.
"""

import random


def expand(workspace, beam, depth, total_hops, lower, upper, scale, budget,
           forbidden_mask, reverse, rng, poll):
    import numpy as np
    arrays = workspace.numpy_arrays
    ptr = arrays['reverse_ptr' if reverse else 'indptr']
    nodes = np.array([label[0] for label in beam], dtype=np.int32)
    counts = ptr[nodes+1]-ptr[nodes]
    parents = np.repeat(np.arange(len(beam)), counts)
    if not len(parents):
        return []
    offsets = np.concatenate([np.arange(ptr[node], ptr[node+1], dtype=np.int32) for node in nodes])
    edges = arrays['reverse_edges'][offsets] if reverse else offsets
    nxt = arrays['sources' if reverse else 'targets'][edges]
    allowed = ~forbidden_mask[nxt]
    # Each parent has only one short path. Mask it without a dense graph copy.
    cursor = 0
    for label, count in zip(beam, counts):
        poll()
        stop = cursor+int(count)
        targets = nxt[cursor:stop]
        for node in label[1]:
            allowed[cursor:stop] &= targets != node
        cursor = stop
    costs = np.array([label[3] for label in beam], dtype=np.float64)[parents]+arrays['variances'][edges]
    means = np.array([label[2] for label in beam], dtype=np.float64)[parents]+arrays['means'][edges]
    remaining = total_hops-depth
    allowed &= costs < budget
    allowed &= ~(means+remaining*workspace.mean_min > upper)
    allowed &= ~(means+remaining*workspace.mean_max < lower)
    selected = np.flatnonzero(allowed)
    if not len(selected):
        return []
    means, costs = means[selected], costs[selected]
    proportion = depth/total_hops
    deviation = np.maximum(np.maximum(lower*proportion-means, means-upper*proportion), 0.)
    # Keep Python's uniform calls in original adjacency order, including its
    # exact rounding. No NumPy random generator or fast-math substitutions.
    if type(rng) is random.Random:
        noise = np.fromiter(iter(rng.random, None), dtype=np.float64, count=len(selected))
        noise = 1.+(1.1-1.)*noise
    else:
        noise = np.fromiter((rng.uniform(1., 1.1) for _ in selected), dtype=np.float64, count=len(selected))
    ranks = (costs+scale*deviation)*noise
    best = np.argsort(ranks, kind='stable')[:workspace.beam_width]
    result = []
    for i in best:
        index = selected[i]
        node = int(nxt[index])
        path = beam[int(parents[index])][1]
        path = [node]+path if reverse else path+[node]
        result.append((node, path, float(means[i]), float(costs[i])))
    poll()
    return result
