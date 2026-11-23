"""
Skinning-weight operations on a predicted rig, for building an exportable asset.

Conventions: ``parents`` is a parent array with ``-1`` at a root (the exporters'
convention -- ``bones.pt``'s ``conns`` marks a root with ``conns[j] == j``
instead); weights are dense ``[V, J]`` per-joint matrices unless said otherwise.
The hop filter and the smoothing are adapted from AniGen's skin utilities.
"""
from collections import deque
from typing import Tuple

import numpy as np
import scipy.sparse as sps


def tree_hops(parents: np.ndarray) -> np.ndarray:
    """[J, J] hop count between joints over the (undirected) forest; pairs in
    different trees get a large value."""
    n = len(parents)
    adj = [[] for _ in range(n)]
    for j, p in enumerate(parents):
        if p >= 0:
            adj[j].append(p)
            adj[p].append(j)
    hops = np.full((n, n), 1 << 29, dtype=np.int32)
    for src in range(n):
        d = hops[src]
        d[src] = 0
        queue = deque([src])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if d[v] > d[u] + 1:
                    d[v] = d[u] + 1
                    queue.append(v)
    return hops


def segment_weights_to_joints(weights: np.ndarray, bone_joints: np.ndarray,
                              parents: np.ndarray) -> np.ndarray:
    """
    Per-segment weights ``[V, Nb]`` (the skinning head's columns, one per skeleton
    edge ``bone_joints[b]``) -> per-joint weights ``[V, J]``.

    A segment's weights go to whichever endpoint is the *parent* of the other in
    ``parents``: that joint's transform is what rotates the segment, and it is
    Blender's convention too (a bone deforms about its head), which is how
    ``bones.pt`` turned each source bone into a (head, tail) joint pair in the
    first place. Leaf joints therefore end up with no weight, like the ``_End``
    bones of an artist rig, and the edge direction the head was scored with does
    not matter -- re-rooting ``parents`` just moves each segment's weight to its
    new root-side endpoint.
    """
    out = np.zeros((weights.shape[0], len(parents)), dtype=np.float32)
    for b, (u, v) in enumerate(np.asarray(bone_joints)):
        if parents[v] == u:
            out[:, u] += weights[:, b]
        elif parents[u] == v:
            out[:, v] += weights[:, b]
        else:
            raise ValueError(f'segment ({u}, {v}) is not an edge of the hierarchy')
    return out


def filter_skinning_weights(weights: np.ndarray, parents: np.ndarray,
                            max_hops: int = None, eps: float = 1e-8) -> np.ndarray:
    """
    Zero every weight on a joint more than ``max_hops`` hops from the vertex's
    strongest joint, then renormalise -- removes stray influences from far parts
    of the skeleton (a hand vertex weighted to the other hand). ``max_hops``
    defaults to AniGen's ``2 * max(1, J // 10)``.
    """
    if max_hops is None:
        max_hops = 2 * max(1, len(parents) // 10)
    anchor = weights.argmax(axis=1)
    keep = tree_hops(parents)[anchor] <= max_hops
    out = np.where(keep, weights, 0.0).astype(np.float32)
    return out / np.maximum(out.sum(axis=1, keepdims=True), eps)


def smooth_skin_weights_on_mesh(faces: np.ndarray, weights: np.ndarray,
                                iterations: int = 10, alpha: float = 0.5) -> np.ndarray:
    """
    ``iterations`` rounds of ``w <- (1 - alpha) w + alpha * mean(neighbours' w)``
    over the mesh's edge graph, renormalised per vertex each round.
    """
    if iterations <= 0 or alpha <= 0:
        return weights
    n = weights.shape[0]
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    adj = sps.coo_matrix((np.ones(len(edges), dtype=np.float32), (edges[:, 0], edges[:, 1])), shape=(n, n))
    adj = ((adj + adj.T) > 0).astype(np.float32).tocsr()
    degree = np.maximum(np.asarray(adj.sum(axis=1)), 1.0)
    alpha = min(float(alpha), 1.0)
    w = np.asarray(weights, dtype=np.float32)
    for _ in range(int(iterations)):
        w = (1.0 - alpha) * w + alpha * (adj @ w) / degree
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    return w


def limit_influences(weights: np.ndarray, k: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """
    Keep each vertex's ``k`` strongest joints, renormalised -- the four of
    glTF's ``JOINTS_0``/``WEIGHTS_0`` and most engines. Returns ``(index [V, k],
    weight [V, k])``, strongest first; unused slots have index 0 and weight 0.
    """
    k = min(k, weights.shape[1])
    idx = np.argsort(-weights, axis=1)[:, :k]
    w = np.take_along_axis(weights, idx, axis=1).astype(np.float32)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    idx = np.where(w > 0, idx, 0)
    return idx, w
