# Railway Regraft

A deterministic railway designer for the
[Beat the Slime Mould kit](https://github.com/LordSecretive/beat-the-slime-mould).
It extends [our previous entry](https://github.com/animus3d/catchment-weave/tree/a75d357673fec5ec9c7856e703f7159488124016)
with dynamic shortest paths, route caches, and large-neighborhood repairs.

```sh
python entry.py city.json network.json
```

Use Python 3.12, NumPy 2.2.6, SciPy 1.15.3, NetworkX 3.4.2 and Numba
0.61.2. Numba compiles the numerical kernels at run time. No binary,
C++ toolchain, downloaded data, or precomputed railway is needed. To
score the practice set, install the kit's dependencies and Numba and run
`python score.py --run /path/to/railway-regraft/entry.py` from the kit.

The unmodified scorer measured **47.4** on the five practice cities and
**47.1** on six additional real-city development maps. All three service
tests passed on each map. The five undisclosed final cities are not part
of either result.

Synthetic comparisons against fictional railways scored 54.2 on six
stress tests, 52.7 on five earlier holdouts, 63.4 on five development
fields, and 50.3 on five new fields generated after freezing the code.
In two runs per case across all 32 maps, network files matched byte
for byte. The longest local run took 435.454 seconds on a shared host.

## Search

1. Estimate service requirements from the population raster and peak
   distribution. Join every peak. The identities of the counted stops
   and the real railway's performance are never inputs.
2. Anneal graphs from minimum spanning trees and triangulations. For a
   new link, compare paths through its two orientations. For a removed
   link, repair only the pairs whose old shortest paths might have used
   it, considering every remaining edge across the affected cut.
3. Move junctions to share track. Price a bend using the shortest-path
   traffic it carries. Cache the service cells of each edge, updating
   just the changed routes on a proposal or rollback.
4. Destroy bends and feeders in a local region, rebuild through nearby
   service discs, and reattach whole arms at alternative Steiner forks.
   A bounded mixed-integer search can exchange several route patches
   at once, with a shared population quota and bridge budget.
5. Pull the routes taut while keeping their contacts inside service
   discs. Recheck each promising network with sampled track points,
   shortest-path stretch and a bridge scan excluding feeder-only trees.

Independent searches use two execution streams, explicit seeds and
fixed iteration counts. Results are combined in seed order, not in
completion order. The principal uncertainty is the service estimate:
unusually well-connected or comprehensive incumbents can beat a
network designed from population alone. Local tests cannot determine
a score on undisclosed cities.
