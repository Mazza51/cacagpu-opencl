import sys, secrets, time
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pyopencl as cl
import puzzle_amd as pa

dev = pa.list_devices()[0][1]
ctx = cl.Context([dev]); q = cl.CommandQueue(ctx)
H, local, n = 256, 64, 12288
prg = pa.build_program(ctx, H)
s = pa.Searcher(ctx, q, prg, n, H, local)
kpr = s.keys_per_round
bad = 0
for (walk_rounds, off) in [(0, 5), (1, -H), (2, H), (3, 0), (4, -77)]:
    seeds = [secrets.randbelow(2**70) + 2**70 for _ in range(n)]
    w = secrets.randbelow(n)
    want = seeds[w] + walk_rounds * kpr + off
    s.seed(seeds); s.set_target(pa.hash160_of_key(want))
    got = None
    # one round per launch, state carried across launches
    for r in range(walk_rounds + 1):
        got = s.run(1)
        if r < walk_rounds and got is not None:
            print("found too early", r); bad += 1
    ok = got == want
    bad += not ok
    print(f"launches={walk_rounds+1} walk={w} off={off:+d} -> {'OK' if ok else 'FAIL'}")
# walk in the last block of the buffer (tests indexing of high tids)
seeds = [secrets.randbelow(2**70) + 2**70 for _ in range(n)]
w = n - 1; want = seeds[w] + 3
s.seed(seeds); s.set_target(pa.hash160_of_key(want))
print("last walk:", "OK" if s.run(1) == want else "FAIL")
print("TOTAL FAILS:", bad)
