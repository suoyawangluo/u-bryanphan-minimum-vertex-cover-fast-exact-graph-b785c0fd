"""Minimum vertex cover size for a batch of graphs (N <= 40).

Reads the single batch file in /input and writes one answer per graph
to /output/<id>.out.

Method: degree-0/1 reductions and connected-component splitting on the
graph, then per component an exact maximum-clique branch and bound
(bitset greedy-coloring bound, BBMC style) on the complement graph,
since min vertex cover = N - max independent set = N - max clique of
the complement.  A max-degree greedy clique seeds the lower bound.
All adjacency is kept in Python int bitmasks.
"""

import os

BIT = [1 << i for i in range(64)]


def max_clique(n, adj):
    """Exact maximum clique size; adj[v] is the neighbor bitmask of v."""
    # Greedy lower bound: grow a clique from a few high-degree starts,
    # always extending with the candidate of largest degree inside the
    # remaining candidate set.
    order = sorted(range(n), key=lambda v: -adj[v].bit_count())
    best = 0
    starts = n if n <= 16 else 3
    for s in order[:starts]:
        cand = adj[s]
        cnt = 1
        while cand:
            v = -1
            bd = -1
            m = cand
            while m:
                lsb = m & -m
                u = lsb.bit_length() - 1
                m ^= lsb
                d = (adj[u] & cand).bit_count()
                if d > bd:
                    bd = d
                    v = u
            cnt += 1
            cand &= adj[v]
        if cnt > best:
            best = cnt

    def expand(cand_mask, depth):
        nonlocal best
        # Greedy coloring of the candidates: vertices sharing a color
        # form an independent set, so a clique takes at most one per
        # color and depth + color bounds any clique through here.
        verts = []
        colors = []
        rest = cand_mask
        color = 0
        while rest:
            color += 1
            avail = rest
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                verts.append(v)
                colors.append(color)
                rest &= ~lsb
                avail &= ~lsb
                avail &= ~adj[v]
        for i in range(len(verts) - 1, -1, -1):
            if depth + colors[i] <= best:
                return
            v = verts[i]
            new_cand = cand_mask & adj[v]
            if new_cand:
                expand(new_cand, depth + 1)
            elif depth + 1 > best:
                best = depth + 1
            cand_mask &= ~BIT[v]

    expand((1 << n) - 1, 0)
    return best


def component_of(adj, alive, start):
    """Bitmask of the connected component of `start` within `alive`."""
    seen = BIT[start]
    frontier = seen
    while frontier:
        nb = 0
        m = frontier
        while m:
            lsb = m & -m
            nb |= adj[lsb.bit_length() - 1]
            m ^= lsb
        frontier = nb & alive & ~seen
        seen |= frontier
    return seen


def vertex_cover_size(n, adj):
    """Exact minimum vertex cover size of one graph."""
    alive = (1 << n) - 1
    answer = 0
    # Reductions: isolated vertices are never needed; for a leaf, some
    # optimum contains its neighbor, so take the neighbor and drop both.
    while True:
        changed = False
        m = alive
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            if not alive & lsb:
                continue
            nb = adj[v] & alive
            d = nb.bit_count()
            if d == 0:
                alive &= ~lsb
                changed = True
            elif d == 1:
                answer += 1
                alive &= ~(nb | lsb)
                changed = True
        if not changed:
            break
    # Solve each remaining component via complement maximum clique.
    rest = alive
    while rest:
        start = (rest & -rest).bit_length() - 1
        comp = component_of(adj, alive, start)
        rest &= ~comp
        if comp == alive and answer == 0:
            full = (1 << n) - 1
            comp_adj = [full & ~adj[v] & ~BIT[v] for v in range(n)]
            return n - max_clique(n, comp_adj)
        verts = []
        m = comp
        while m:
            lsb = m & -m
            verts.append(lsb.bit_length() - 1)
            m ^= lsb
        k = len(verts)
        pos = {v: i for i, v in enumerate(verts)}
        full_k = (1 << k) - 1
        comp_adj = [0] * k
        for v in verts:
            nb = adj[v] & comp
            mask = 0
            while nb:
                lsb = nb & -nb
                nb ^= lsb
                mask |= BIT[pos[lsb.bit_length() - 1]]
            comp_adj[pos[v]] = full_k & ~mask & ~BIT[pos[v]]
        answer += k - max_clique(k, comp_adj)
    return answer


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as fh:
        data = list(map(int, fh.read().split()))
    answers = []
    cache = {}
    i = 1
    for _ in range(data[0]):
        n = data[i]
        m = data[i + 1]
        i += 2
        adj = [0] * n
        end = i + 2 * m
        while i < end:
            u = data[i]
            v = data[i + 1]
            i += 2
            adj[u] |= BIT[v]
            adj[v] |= BIT[u]
        key = (n, tuple(adj))
        ans = cache.get(key)
        if ans is None:
            ans = vertex_cover_size(n, adj)
            cache[key] = ans
        answers.append(str(ans))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + out_name, "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
