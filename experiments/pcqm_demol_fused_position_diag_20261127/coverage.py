"""Count matched straight/bent three-ring isomer groups using only fixed graphs."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from molgap.research_memory.paths import file_digest
from molgap.demol_cin import _find_chordless_rings
from molgap.pcqm_topology import load_packed_topology_shard

SHARD_SHA = "f8c0d054d4794ce9a8887e6c1799806d89533f6ed3aeb93f3e838b7319ac842a"
MIN_GROUPS = 20


def fused_key(graph):
    atoms = graph.x.tolist()
    bonds = {(u, v): tuple(attr) for (u, v), attr in
             zip(graph.edge_index.T.tolist(), graph.edge_attr.tolist()) if u < v}
    rings = _find_chordless_rings(len(atoms), list(bonds), bonds)
    if len(rings) != 3 or any(len(ring) != 6 for ring in rings):
        return None
    core = set().union(*map(set, rings))
    if len(core) != 14 or any(atoms[u][0] != 5 or atoms[u][7] != 1 for u in core):
        return None
    perimeters = [[tuple(sorted((u, v))) for u, v in zip(ring, ring[1:] + ring[:1])]
                  for ring in rings]
    if any(bonds[edge][0] != 3 for perimeter in perimeters for edge in perimeter):
        return None
    common = [set(perimeters[i]) & set(perimeters[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    if sorted(map(len, common)) != [0, 1, 1]:
        return None
    central = (2, 1, 0)[next(i for i, edges in enumerate(common) if not edges)]
    fusion = set().union(*common)
    first, second = sorted(perimeters[central].index(edge) for edge in fusion)
    gap = min(second - first, 6 - (second - first))
    if gap not in (2, 3):
        return None
    kind = "straight" if gap == 3 else "bent"
    core_id = tuple(sorted(tuple(atoms[u]) for u in core))
    attachments = [edge for edge in bonds if (edge[0] in core) != (edge[1] in core)]
    if not attachments and len(atoms) == len(core):
        return kind, (core_id,)
    if len(attachments) != 1:
        return None

    edge, = attachments
    u, root = edge if edge[0] in core else edge[::-1]
    neighbors = defaultdict(list)
    for (v, w), bond in bonds.items():
        if v not in core and w not in core:
            neighbors[v].append((w, bond))
            neighbors[w].append((v, bond))
    seen = set()
    def tree(node, parent):
        if node in seen:
            raise ValueError("cycle")
        seen.add(node)
        return (tuple(atoms[node]), tuple(sorted((b, tree(child, node))
                                                  for child, b in neighbors[node] if child != parent)))
    try:
        substituent = tree(root, None)
    except ValueError:
        return None
    if len(seen) != len(atoms) - len(core):
        return None
    ring_index, = [i for i, ring in enumerate(rings) if u in ring]
    ring = rings[ring_index]
    position = ring.index(u)
    fusion_positions = [i for i, node in enumerate(ring) if any(node in f for f in fusion)]
    distance = min(min(abs(position - i), 6 - abs(position - i)) for i in fusion_positions)
    return kind, (core_id, ring_index == central, distance, bonds[edge], substituent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    args = parser.parse_args()
    if file_digest(args.shard) != SHARD_SHA:
        raise ValueError("Fixed 100K development shard hash mismatch")
    data = load_packed_topology_shard(args.shard)
    if data.data.source_idx.reshape(-1).tolist() != list(range(100000, 150000)):
        raise ValueError("Development row identities changed")
    counts = Counter()
    groups = defaultdict(dict)
    for graph in data:
        result = fused_key(graph)
        if result:
            kind, key = result
            counts[kind] += 1
            groups[key].setdefault(kind, int(graph.source_idx.item()))
    pairs = sorted([group["straight"], group["bent"]] for group in groups.values() if len(group) == 2)
    print(json.dumps({"development_rows": len(data), "shard_sha256": SHARD_SHA, "topology_counts": dict(counts),
                      "matched_groups": len(pairs), "required_groups": MIN_GROUPS,
                      "eligible": len(pairs) >= MIN_GROUPS, "matched_source_indices": pairs}))


if __name__ == "__main__":
    main()
