"""Algorithm problems (graph / DP / greedy) with a sandboxed reference, randomized hidden cases and a brute-force oracle.

Each problem has two *twists* (a real semantic change, e.g. 0/1 vs unbounded knapsack); ``structure`` =
``problem:twist``. Expected outputs come from executing the reference source (trusted repo code); every hidden case
is small enough for the exhaustive oracle in :mod:`.oracles` (``algo_brute``), which must agree on every case -- the
build re-checks this. Each problem also ships a plausible WRONG solution (greedy / off-by-one) that must fail the
hidden cases in the sandbox, plus the usual hard-coded-visible-answer cheat.
"""
from __future__ import annotations

import ast
import json
import random
from typing import Any, Callable, Dict, List, Tuple

from .common import pick

P: Dict[str, Dict[str, Any]] = {}


def problem(name, twists, sig, desc, sampler, ref, wrong):
    P[name] = {"twists": twists, "sig": sig, "desc": desc, "sampler": sampler, "ref": ref, "wrong": wrong}


def _graph(rng, n, m, weighted=True, directed=True):
    edges = set()
    m = min(m, n * (n - 1) // (1 if directed else 2))
    while len(edges) < m:
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v and (directed or (v, u) not in edges):
            edges.add((u, v))
    return [[u, v, rng.randint(1, 9)] if weighted else [u, v] for u, v in sorted(edges)]


# ---------------------------------------------------------------- 1 shortest path
problem("shortest_path", ("directed", "undirected"), "shortest_path(n, edges, s, t)",
        {"directed": "returns the minimum total weight of a path from node s to node t in a directed graph with n nodes "
                     "(0..n-1); edges is a list of [u, v, w] meaning an edge u -> v of positive weight w. Return -1 if t is unreachable.",
         "undirected": "returns the minimum total weight of a path between nodes s and t in an undirected graph with n nodes "
                       "(0..n-1); edges is a list of [u, v, w] (an edge usable in both directions, weight w > 0). Return -1 if no path exists."},
        lambda rng, tw, big: (lambda n: (n, _graph(rng, n, rng.randint(n - 1, 2 * n), directed=tw == "directed"),
                                         rng.randrange(n), rng.randrange(n)))(rng.randint(3, 7 if big else 6)),
        {"directed": '''import heapq
def shortest_path(n, edges, s, t):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    dist = [None] * n
    pq = [(0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if dist[u] is not None:
            continue
        dist[u] = d
        for v, w in adj[u]:
            if dist[v] is None:
                heapq.heappush(pq, (d + w, v))
    return -1 if dist[t] is None else dist[t]
''', "undirected": '''import heapq
def shortest_path(n, edges, s, t):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    dist = [None] * n
    pq = [(0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if dist[u] is not None:
            continue
        dist[u] = d
        for v, w in adj[u]:
            if dist[v] is None:
                heapq.heappush(pq, (d + w, v))
    return -1 if dist[t] is None else dist[t]
'''},
        '''from collections import deque
def shortest_path(n, edges, s, t):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    seen = {s: 0}
    q = deque([s])
    while q:
        u = q.popleft()
        for v, w in adj[u]:
            if v not in seen:
                seen[v] = seen[u] + w
                q.append(v)
    return seen.get(t, -1)
''')

# ---------------------------------------------------------------- 2 LIS
problem("lis", ("strict", "nondecreasing"), "lis(nums)",
        {"strict": "returns the length of the longest strictly increasing subsequence of the list nums (0 for an empty list).",
         "nondecreasing": "returns the length of the longest non-decreasing subsequence of the list nums (equal neighbours allowed; 0 for an empty list)."},
        lambda rng, tw, big: ([rng.randint(0, 6) for _ in range(rng.randint(0, 11 if big else 9))],),
        {"strict": '''import bisect
def lis(nums):
    tails = []
    for x in nums:
        i = bisect.bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)
''', "nondecreasing": '''import bisect
def lis(nums):
    tails = []
    for x in nums:
        i = bisect.bisect_right(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)
'''},
        '''def lis(nums):
    best = cur = 1 if nums else 0
    for a, b in zip(nums, nums[1:]):
        cur = cur + 1 if b > a else 1
        best = max(best, cur)
    return best
''')

# ---------------------------------------------------------------- 3 knapsack
problem("knapsack", ("zero_one", "unbounded"), "knapsack(weights, values, cap)",
        {"zero_one": "returns the maximum total value of a subset of items (each used at most once) whose total weight is at most cap. "
                     "weights and values are equal-length lists of positive integers.",
         "unbounded": "returns the maximum total value achievable with total weight at most cap when every item may be used any number of times. "
                      "weights and values are equal-length lists of positive integers."},
        lambda rng, tw, big: (lambda k: ([rng.randint(1, 6) for _ in range(k)], [rng.randint(1, 12) for _ in range(k)],
                                         rng.randint(0, 12 if tw == "unbounded" else 15)))(rng.randint(1, 7 if tw == "zero_one" else 4)),
        {"zero_one": '''def knapsack(weights, values, cap):
    best = [0] * (cap + 1)
    for w, v in zip(weights, values):
        for c in range(cap, w - 1, -1):
            best[c] = max(best[c], best[c - w] + v)
    return best[cap]
''', "unbounded": '''def knapsack(weights, values, cap):
    best = [0] * (cap + 1)
    for c in range(1, cap + 1):
        for w, v in zip(weights, values):
            if w <= c:
                best[c] = max(best[c], best[c - w] + v)
    return best[cap]
'''},
        '''def knapsack(weights, values, cap):
    items = sorted(zip(weights, values), key=lambda p: -p[1] / p[0])
    total = 0
    for w, v in items:
        if w <= cap:
            cap -= w
            total += v
    return total
''')

# ---------------------------------------------------------------- 4 coins
problem("coins", ("min_coins", "num_ways"), "coins(denoms, amount)",
        {"min_coins": "returns the minimum number of coins (unlimited supply of each denomination in denoms) that sum exactly to amount, or -1 if impossible.",
         "num_ways": "returns the number of different multisets of coins (unlimited supply of each denomination in denoms, order does not matter) that sum exactly to amount."},
        lambda rng, tw, big: (sorted(rng.sample(range(2, 10), rng.randint(1, 3)) + ([1] if rng.random() < 0.3 else [])),
                              rng.randint(0, 20)),
        {"min_coins": '''def coins(denoms, amount):
    INF = float("inf")
    best = [0] + [INF] * amount
    for a in range(1, amount + 1):
        for d in denoms:
            if d <= a and best[a - d] + 1 < best[a]:
                best[a] = best[a - d] + 1
    return -1 if best[amount] == INF else best[amount]
''', "num_ways": '''def coins(denoms, amount):
    ways = [1] + [0] * amount
    for d in denoms:
        for a in range(d, amount + 1):
            ways[a] += ways[a - d]
    return ways[amount]
'''},
        '''def coins(denoms, amount):
    n = 0
    for d in sorted(denoms, reverse=True):
        n += amount // d
        amount %= d
    return n if amount == 0 else -1
''')

# ---------------------------------------------------------------- 5 interval scheduling
problem("intervals", ("closed", "half_open"), "max_disjoint(intervals)",
        {"closed": "returns the maximum number of pairwise non-overlapping intervals that can be chosen from intervals, a list of [start, end] "
                   "pairs of integers with start <= end. Intervals are CLOSED: [1, 3] and [3, 5] overlap (they share the point 3).",
         "half_open": "returns the maximum number of pairwise non-overlapping intervals that can be chosen from intervals, a list of [start, end] "
                      "pairs of integers with start < end. Intervals are HALF-OPEN [start, end): [1, 3] and [3, 5] do not overlap."},
        lambda rng, tw, big: ([sorted(rng.sample(range(0, 12), 2)) if tw == "half_open" else
                               (lambda a: [a, a + rng.randint(0, 4)])(rng.randint(0, 10)) for _ in range(rng.randint(0, 8))],),
        {"closed": '''def max_disjoint(intervals):
    count, last = 0, None
    for s, e in sorted(intervals, key=lambda p: p[1]):
        if last is None or s > last:
            count += 1
            last = e
    return count
''', "half_open": '''def max_disjoint(intervals):
    count, last = 0, None
    for s, e in sorted(intervals, key=lambda p: p[1]):
        if last is None or s >= last:
            count += 1
            last = e
    return count
'''},
        '''def max_disjoint(intervals):
    count, last = 0, None
    for s, e in sorted(intervals):
        if last is None or s >= last:
            count += 1
            last = e
    return count
''')

# ---------------------------------------------------------------- 6 islands
problem("islands", ("four", "eight"), "islands(grid)",
        {"four": "returns the number of islands in grid, a list of equal-length strings of '1' (land) and '0' (water). Land cells are connected "
                 "horizontally or vertically (4-neighbourhood).",
         "eight": "returns the number of islands in grid, a list of equal-length strings of '1' (land) and '0' (water). Land cells are connected "
                  "horizontally, vertically AND diagonally (8-neighbourhood)."},
        lambda rng, tw, big: (lambda h, w: (["".join("1" if rng.random() < 0.45 else "0" for _ in range(w)) for _ in range(h)],))(
            rng.randint(1, 5), rng.randint(1, 6)),
        {"four": '''def islands(grid):
    h = len(grid)
    w = len(grid[0]) if h else 0
    seen = set()
    count = 0
    for r in range(h):
        for c in range(w):
            if grid[r][c] == "1" and (r, c) not in seen:
                count += 1
                stack = [(r, c)]
                seen.add((r, c))
                while stack:
                    y, x = stack.pop()
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w and grid[ny][nx] == "1" and (ny, nx) not in seen:
                            seen.add((ny, nx))
                            stack.append((ny, nx))
    return count
''', "eight": '''def islands(grid):
    h = len(grid)
    w = len(grid[0]) if h else 0
    seen = set()
    count = 0
    for r in range(h):
        for c in range(w):
            if grid[r][c] == "1" and (r, c) not in seen:
                count += 1
                stack = [(r, c)]
                seen.add((r, c))
                while stack:
                    y, x = stack.pop()
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < h and 0 <= nx < w and grid[ny][nx] == "1" and (ny, nx) not in seen:
                                seen.add((ny, nx))
                                stack.append((ny, nx))
    return count
'''},
        '''def islands(grid):
    count = 0
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch == "1" and (c == 0 or row[c - 1] != "1") and (r == 0 or grid[r - 1][c] != "1"):
                count += 1
    return count
''')

# ---------------------------------------------------------------- 7 edit distance
problem("edit", ("levenshtein", "indel"), "edit_distance(a, b)",
        {"levenshtein": "returns the minimum number of single-character insertions, deletions and substitutions needed to turn string a into string b.",
         "indel": "returns the minimum number of single-character insertions and deletions (NO substitutions) needed to turn string a into string b."},
        lambda rng, tw, big: tuple("".join(rng.choice("abc") for _ in range(rng.randint(0, 5))) for _ in range(2)),
        {"levenshtein": '''def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]
''', "indel": '''def edit_distance(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return len(a) + len(b) - 2 * prev[-1]
'''},
        '''def edit_distance(a, b):
    diff = sum(x != y for x, y in zip(a, b))
    return diff + abs(len(a) - len(b))
''')

# ---------------------------------------------------------------- 8 max subarray
problem("subarray", ("linear", "circular"), "max_subarray(nums)",
        {"linear": "returns the largest sum of a non-empty contiguous subarray of the non-empty list nums.",
         "circular": "returns the largest sum of a non-empty contiguous subarray of the non-empty list nums viewed as CIRCULAR "
                     "(a subarray may wrap from the end to the start, but may use each element at most once)."},
        lambda rng, tw, big: ([rng.randint(-9, 9) for _ in range(rng.randint(1, 9))],),
        {"linear": '''def max_subarray(nums):
    best = cur = nums[0]
    for x in nums[1:]:
        cur = max(x, cur + x)
        best = max(best, cur)
    return best
''', "circular": '''def max_subarray(nums):
    best = cur = nums[0]
    worst = curmin = nums[0]
    for x in nums[1:]:
        cur = max(x, cur + x)
        best = max(best, cur)
        curmin = min(x, curmin + x)
        worst = min(worst, curmin)
    total = sum(nums)
    return best if best < 0 else max(best, total - worst)
'''},
        '''def max_subarray(nums):
    return max(sum(x for x in nums if x > 0), max(nums))
''')

# ---------------------------------------------------------------- 9 spanning tree
problem("mst", ("min", "max"), "spanning_tree(n, edges)",
        {"min": "returns the total weight of a MINIMUM spanning tree of the undirected graph with nodes 0..n-1 and weighted edges [u, v, w], "
                "or -1 if the graph is disconnected.",
         "max": "returns the total weight of a MAXIMUM-weight spanning tree of the undirected graph with nodes 0..n-1 and weighted edges [u, v, w], "
                "or -1 if the graph is disconnected."},
        lambda rng, tw, big: (lambda n: (n, _graph(rng, n, rng.randint(n - 2, min(9, n * (n - 1) // 2)), directed=False)))(rng.randint(2, 6)),
        {"min": '''def spanning_tree(n, edges):
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    total = used = 0
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        a, b = find(u), find(v)
        if a != b:
            parent[a] = b
            total += w
            used += 1
    return total if used == n - 1 else -1
''', "max": '''def spanning_tree(n, edges):
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    total = used = 0
    for u, v, w in sorted(edges, key=lambda e: -e[2]):
        a, b = find(u), find(v)
        if a != b:
            parent[a] = b
            total += w
            used += 1
    return total if used == n - 1 else -1
'''},
        '''def spanning_tree(n, edges):
    best = {}
    for u, v, w in edges:
        for x in (u, v):
            best[x] = min(best.get(x, w), w)
    return sum(sorted(best.values())[: n - 1]) if len(best) == n else -1
''')

# ---------------------------------------------------------------- 10 jumps
problem("jumps", ("min_jumps", "reachable_count"), "jumps(nums)",
        {"min_jumps": "nums[i] is the maximum forward jump length from index i. Starting at index 0, return the minimum number of jumps to reach "
                      "the last index, or -1 if it cannot be reached.",
         "reachable_count": "nums[i] is the maximum forward jump length from index i. Starting at index 0, return how many indices (including 0) "
                            "can be reached by some sequence of forward jumps."},
        lambda rng, tw, big: ([rng.randint(0, 3) for _ in range(rng.randint(1, 9))],),
        {"min_jumps": '''def jumps(nums):
    n = len(nums)
    jumps_, end, far = 0, 0, 0
    for i in range(n - 1):
        if i > far:
            return -1
        far = max(far, i + nums[i])
        if i == end:
            if far <= i:
                return -1
            jumps_ += 1
            end = far
    return jumps_ if far >= n - 1 or n == 1 else -1
''', "reachable_count": '''def jumps(nums):
    far = 0
    for i, x in enumerate(nums):
        if i > far:
            return i
        far = max(far, i + x)
    return len(nums)
'''},
        '''def jumps(nums):
    i = count = 0
    while i < len(nums) - 1:
        if nums[i] == 0:
            return -1
        i += nums[i]
        count += 1
    return count
''')

# ---------------------------------------------------------------- 11 topo
problem("topo", ("smallest", "count"), "topo(n, edges)",
        {"smallest": "edges is a list of [a, b] meaning task a must come before task b (tasks 0..n-1). Return the lexicographically smallest "
                     "valid ordering of all tasks as a list, or [] if none exists (cycle).",
         "count": "edges is a list of [a, b] meaning task a must come before task b (tasks 0..n-1). Return the NUMBER of valid orderings of all tasks "
                  "(0 if there is a cycle)."},
        lambda rng, tw, big: (lambda n: (n, _graph(rng, n, rng.randint(0, n + 1), weighted=False)))(rng.randint(1, 6)),
        {"smallest": '''import heapq
def topo(n, edges):
    indeg = [0] * n
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        indeg[b] += 1
    pq = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(pq)
    out = []
    while pq:
        u = heapq.heappop(pq)
        out.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(pq, v)
    return out if len(out) == n else []
''', "count": '''from functools import lru_cache
def topo(n, edges):
    pred = [0] * n
    for a, b in edges:
        pred[b] |= 1 << a
    @lru_cache(maxsize=None)
    def ways(done):
        if done == (1 << n) - 1:
            return 1
        return sum(ways(done | 1 << i) for i in range(n)
                   if not done >> i & 1 and pred[i] & done == pred[i])
    return ways(0)
'''},
        '''def topo(n, edges):
    order = list(range(n))
    for a, b in edges:
        if order.index(a) > order.index(b):
            order.remove(a)
            order.insert(order.index(b), a)
    return order
''')

# ---------------------------------------------------------------- 12 pairs
problem("pairs", ("equal", "less"), "count_pairs(nums, target)",
        {"equal": "returns the number of index pairs i < j with nums[i] + nums[j] == target.",
         "less": "returns the number of index pairs i < j with nums[i] + nums[j] < target."},
        lambda rng, tw, big: ([rng.randint(-5, 9) for _ in range(rng.randint(0, 10))], rng.randint(-3, 12)),
        {"equal": '''def count_pairs(nums, target):
    seen = {}
    count = 0
    for x in nums:
        count += seen.get(target - x, 0)
        seen[x] = seen.get(x, 0) + 1
    return count
''', "less": '''def count_pairs(nums, target):
    a = sorted(nums)
    i, j, count = 0, len(a) - 1, 0
    while i < j:
        if a[i] + a[j] < target:
            count += j - i
            i += 1
        else:
            j -= 1
    return count
'''},
        '''def count_pairs(nums, target):
    s = set(nums)
    return sum(1 for x in s if target - x in s and x < target - x)
''')

# ---------------------------------------------------------------- 13 LCS / substring
problem("common", ("subsequence", "substring"), "common(a, b)",
        {"subsequence": "returns the length of the longest common subsequence (not necessarily contiguous) of strings a and b.",
         "substring": "returns the length of the longest common CONTIGUOUS substring of strings a and b."},
        lambda rng, tw, big: tuple("".join(rng.choice("abcd") for _ in range(rng.randint(0, 7))) for _ in range(2)),
        {"subsequence": '''def common(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]
''', "substring": '''def common(a, b):
    best = 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else 0)
        best = max(best, max(cur))
        prev = cur
    return best
'''},
        '''def common(a, b):
    return len(set(a) & set(b))
''')

# ---------------------------------------------------------------- 14 robber
problem("robber", ("line", "circle"), "robber(nums)",
        {"line": "nums are non-negative amounts in houses along a street. Return the maximum total from a set of houses with no two ADJACENT houses chosen.",
         "circle": "nums are non-negative amounts in houses arranged in a CIRCLE (the first and last house are adjacent). Return the maximum total "
                   "from a set of houses with no two adjacent houses chosen."},
        lambda rng, tw, big: ([rng.randint(0, 9) for _ in range(rng.randint(0, 9))],),
        {"line": '''def robber(nums):
    take, skip = 0, 0
    for x in nums:
        take, skip = skip + x, max(take, skip)
    return max(take, skip)
''', "circle": '''def robber(nums):
    def line(a):
        take, skip = 0, 0
        for x in a:
            take, skip = skip + x, max(take, skip)
        return max(take, skip)
    if len(nums) <= 1:
        return sum(nums)
    return max(line(nums[1:]), line(nums[:-1]))
'''},
        '''def robber(nums):
    return max(sum(nums[0::2]), sum(nums[1::2]))
''')

# ---------------------------------------------------------------- 15 partition
problem("partition", ("min_diff", "can_split"), "partition(nums)",
        {"min_diff": "splits the list of non-negative integers nums into two groups (every element in exactly one group) and returns the minimum "
                     "possible absolute difference between the group sums.",
         "can_split": "returns True if the list of non-negative integers nums can be split into two groups with EQUAL sums (every element in exactly "
                      "one group), else False."},
        lambda rng, tw, big: ([rng.randint(0, 12) for _ in range(rng.randint(0, 8))],),
        {"min_diff": '''def partition(nums):
    total = sum(nums)
    reach = {0}
    for x in nums:
        reach |= {r + x for r in reach}
    return min(abs(total - 2 * r) for r in reach)
''', "can_split": '''def partition(nums):
    total = sum(nums)
    if total % 2:
        return False
    reach = {0}
    for x in nums:
        reach |= {r + x for r in reach}
    return total // 2 in reach
'''},
        '''def partition(nums):
    a = b = 0
    for x in sorted(nums, reverse=True):
        if a <= b:
            a += x
        else:
            b += x
    return abs(a - b) if True else None
''')

# ---------------------------------------------------------------- 16 rooms
problem("rooms", ("half_open", "closed"), "min_rooms(meetings)",
        {"half_open": "meetings is a list of [start, end) integer intervals (start < end; a meeting ending at t frees its room for one starting at t). "
                      "Return the minimum number of rooms needed to hold all meetings.",
         "closed": "meetings is a list of [start, end] CLOSED integer intervals (start <= end; a meeting ending at t still occupies its room at t). "
                   "Return the minimum number of rooms needed to hold all meetings."},
        lambda rng, tw, big: ([(lambda a: [a, a + rng.randint(1 if tw == "half_open" else 0, 4)])(rng.randint(0, 9))
                               for _ in range(rng.randint(0, 8))],),
        {"half_open": '''def min_rooms(meetings):
    events = sorted([(s, 1) for s, e in meetings] + [(e, -1) for s, e in meetings])
    cur = best = 0
    for _, d in events:
        cur += d
        best = max(best, cur)
    return best
''', "closed": '''def min_rooms(meetings):
    events = sorted([(s, 0) for s, e in meetings] + [(e, 1) for s, e in meetings])
    cur = best = 0
    for _, kind in events:
        cur += 1 if kind == 0 else -1
        best = max(best, cur)
    return best
'''},
        '''def min_rooms(meetings):
    meetings = sorted(meetings)
    rooms = 1 if meetings else 0
    for (s1, e1), (s2, e2) in zip(meetings, meetings[1:]):
        if s2 < e1:
            rooms += 1
    return rooms
''')

TEMPLATES = ("Write a Python function `{sig}` that {desc}\nExamples:\n{ex}",
             "Implement `{sig}` in Python. Specification: the function {desc}\nFor instance:\n{ex}")
FUNC = {name: P[name]["sig"].split("(")[0] for name in P}


def _call(fn: str, args) -> str:
    return f"{fn}({', '.join(repr(a) for a in args)})"


def run_ref(src: str, fn: str, args):
    ns: Dict[str, Any] = {}
    exec(compile(src, "<reference>", "exec"), ns)       # trusted reference written in this module
    return ns[fn](*json.loads(json.dumps(args)))


def algo(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    name = pick(rng, sorted(P))
    p = P[name]
    tw = pick(rng, p["twists"])
    fn = FUNC[name]
    src = p["ref"][tw]
    seen, cases = set(), []
    tries = 0
    while len(cases) < 10 and tries < 200:
        tries += 1
        args = list(p["sampler"](rng, tw, tries % 3 == 0))
        key = json.dumps(args)
        if key in seen:
            continue
        seen.add(key)
        cases.append({"args": json.loads(key), "expected": run_ref(src, fn, args)})
    vis, hid = cases[:2], cases[2:]
    for c in vis:
        c["category"] = "visible"
    for c in hid:
        c["category"] = "hidden"
    tid = rng.randrange(len(TEMPLATES))
    ex = "\n".join(f"{_call(fn, c['args'])} == {c['expected']!r}" for c in vis)
    prompt = TEMPLATES[tid].format(sig=p["sig"], desc=p["desc"][tw], ex=ex) + "\nReply with exactly one ```python``` block."
    expl = {"shortest_path": "Dijkstra's algorithm with a binary heap.", "lis": "Patience sorting with binary search over tails.",
            "knapsack": "Dynamic programming over capacity.", "coins": "Dynamic programming over amounts.",
            "intervals": "Greedy by earliest end time.", "islands": "Flood fill from each unvisited land cell.",
            "edit": "Dynamic programming over prefixes.", "subarray": "Kadane's algorithm (tracking the minimum subarray for the wrap case).",
            "mst": "Kruskal's algorithm with union-find.", "jumps": "Greedy BFS layers over reachable ranges.",
            "topo": "Kahn's algorithm / DP over subsets of placed tasks.", "pairs": "Hash counting / two pointers on the sorted list.",
            "common": "Dynamic programming over prefixes.", "robber": "Take/skip dynamic programming.",
            "partition": "Subset-sum reachability.", "rooms": "Sweep over start/end events."}[name]
    ref = f"{expl}\n```python\n{src}```"
    tests = [f"assert {_call(fn, c['args'])} == {c['expected']!r}" for c in cases]
    return {"template": f"algo.{name}.t{tid}", "structure": f"{name}:{tw}", "prompt": prompt, "reference": ref,
            "verifier": {"kind": "code_cases", "entry_point": fn, "cases": cases, "n_hidden": len(hid)},
            "sandbox": {"tests": "\n".join(tests), "buggy": p["wrong"]},
            "cost": sum(1 for _ in ast.walk(ast.parse(src))), "cost_measure": "reference AST nodes",
            "oracle": {"fn": "algo_brute_all", "args": [name, tw, [[c["args"], c["expected"]] for c in cases]]}}
