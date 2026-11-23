"""
Skeleton orderings and joint-label text normalisation shared by the inference
pipeline and the models it runs.

A skeleton is ``(joints [J, 3], conn [J])``: joint positions and a parent array
in which ``conn[j] == j`` marks a root. Several roots (a forest) are allowed.

Every ordering visits siblings and roots in ascending z-y-x, so it is a function
of the geometry alone and matches the order the models were trained on.
"""
from typing import *

import heapq
import re
from collections import deque, defaultdict

import torch


__all__ = [
    'bfs_bone_order',
    'parents_first_order',
    'root_at_lowest',
    'serialise_joints',
    'label_to_text',
]


def _zyx_key(joints: torch.Tensor) -> Callable[[int], Tuple[float, float, float]]:
    pos = joints.tolist()
    return lambda j: (pos[j][2], pos[j][1], pos[j][0])


def bfs_bone_order(joints: torch.Tensor, conn: torch.Tensor) -> torch.Tensor:
    """
    MagicArticulate's hierarchical bone ordering: each bone is emitted, as a
    ``(parent, child)`` joint-index pair, when its child joint is reached by a
    breadth-first walk from the root(s).

    Root "bones" (``conn[j] == j``) are not emitted. This is the order the
    skinning model reads bones in.

    Returns:
        [num_bones, 2] int64 tensor of (parent, child) joint indices.
    """
    parents = [int(p) for p in conn.tolist()]
    key = _zyx_key(joints)

    children = defaultdict(list)
    roots = []
    for j, p in enumerate(parents):
        if p == j:
            roots.append(j)
        else:
            children[p].append(j)
    roots.sort(key=key)
    for c in children.values():
        c.sort(key=key)

    order = []
    visited = [False] * len(parents)
    queue = deque(roots)
    for r in roots:
        visited[r] = True
    while queue:
        node = queue.popleft()
        for child in children[node]:
            if visited[child]:
                continue
            visited[child] = True
            order.append([parents[child], child])
            queue.append(child)

    # Anything the walk could not reach (a cycle) is appended rather than dropped.
    order.extend([[parents[j], j] for j, seen in enumerate(visited)
                  if not seen and parents[j] != j])
    return torch.tensor(order, dtype=torch.int64).reshape(-1, 2)


def parents_first_order(joints: torch.Tensor, conn: torch.Tensor,
                        order: str = 'bfs') -> torch.Tensor:
    """
    A permutation of ``0..J-1`` in which every joint follows its parent.

    Roots come first, then the joints in breadth-first (``'bfs'``) or depth-first
    (``'dfs'``) visit order. ``'spatial'`` emits, at each step, the lowest joint
    whose parent is already out; on a tree rooted at its lowest joint (see
    ``root_at_lowest``) that is a sweep upwards through the rig.
    """
    assert order in ('bfs', 'dfs', 'spatial'), \
        f"order must be 'bfs', 'dfs' or 'spatial', got {order!r}"
    parents = [int(p) for p in conn.tolist()]
    key = _zyx_key(joints)

    children = defaultdict(list)
    roots = []
    for j, p in enumerate(parents):
        (roots if p == j else children[p]).append(j)
    roots.sort(key=key)
    for c in children.values():
        c.sort(key=key)

    sequence = []
    if order == 'spatial':
        heap = [(key(j), j) for j in roots]
        heapq.heapify(heap)
        while heap:
            _, j = heapq.heappop(heap)
            sequence.append(j)
            for c in children[j]:
                heapq.heappush(heap, (key(c), c))
    elif order == 'dfs':
        stack = roots[::-1]
        while stack:
            j = stack.pop()
            sequence.append(j)
            stack.extend(children[j][::-1])
    else:
        queue = deque(roots)
        while queue:
            j = queue.popleft()
            sequence.append(j)
            queue.extend(children[j])

    if len(sequence) != len(parents):
        raise ValueError(f'skeleton is not a forest: reached {len(sequence)} of '
                         f'{len(parents)} joints')
    return torch.tensor(sequence, dtype=torch.int64)


def root_at_lowest(joints: torch.Tensor, conn: torch.Tensor) -> torch.Tensor:
    """
    The parent array of the same forest with every tree re-rooted at its lowest
    joint in z-y-x.
    """
    parents = [int(p) for p in conn.tolist()]
    key = _zyx_key(joints)
    adj = defaultdict(list)
    for j, p in enumerate(parents):
        if p != j:
            adj[j].append(p)
            adj[p].append(j)
    new = list(range(len(parents)))
    seen = set()
    for start in sorted(range(len(parents)), key=key):
        if start in seen:
            continue
        seen.add(start)
        queue = deque([start])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    new[v] = u
                    queue.append(v)
    return torch.tensor(new, dtype=conn.dtype)


def serialise_joints(joints: torch.Tensor, conn: torch.Tensor,
                     label_order: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    The joint serialisation the joint-labelling model reads.

    Returns ``(order, parents)``: the permutation of ``0..J-1`` to serialise the
    joints in, and each serialised joint's parent as a position in that sequence
    (a root points at itself). Under ``'spatial'`` the forest is first re-rooted
    at its lowest joints.
    """
    if label_order == 'spatial':
        conn = root_at_lowest(joints, conn)
    order = parents_first_order(joints, conn, label_order)
    position = torch.empty_like(order)
    position[order] = torch.arange(len(order))
    return order, position[conn[order]]


_LABEL_TAIL = re.compile(r'_tail(\.\d+)?$')
_LABEL_SIDE = {'l': 'left', 'r': 'right'}


def label_to_text(label: str) -> str:
    """
    some text standardization
    """
    tail = _LABEL_TAIL.search(label) is not None
    s = _LABEL_TAIL.sub('', label)
    s = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', s)              # foreArm -> fore Arm
    s = re.sub(r'(?<=[A-Z])(?=[A-Z][a-z])', ' ', s)         # LFinger -> L Finger
    s = re.sub(r'(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])', ' ', s)
    words = []
    for w in re.split(r'[\W_]+', s.lower()):
        if not w:
            continue
        if w.isdigit():
            w = str(int(w))
        words.append(_LABEL_SIDE.get(w, w))
    if tail:
        words.append('end')
    return ' '.join(words) if words else label.strip().lower()
