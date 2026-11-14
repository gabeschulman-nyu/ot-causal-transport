# Results

Every folder named here records the git commit it was run from in `run_metadata*.json`, and `docs/cluster.md` lists
the command behind it.

## Simulations of Torous et al.

`results/torous_sims`: pending.

## Card and Krueger

`results/card_krueger`: pending.

## Earlier studies

Code and results are in the read-only repository `gabeschulman-nyu/ot-causal-transport-archive`, under the git tags `archive/six-datasets` and
`archive/early-studies`; the Tahoe-100M work
continues in `gabeschulman-nyu/tahoe-cic-flow`.

All W2 values and exact OT maps in those studies were computed with POT's default cap of 100,000 network simplex
iterations, which stops short of the optimum at a few thousand points per side. Every Tahoe task hit the cap, so the
earlier Tahoe W2 values are upper bounds and the earlier "OT map" rows used a plan that is not optimal. On random
5-dimensional samples of the Tahoe sizes the capped W2 was 1% to 6% too high. `cic.exact_plan` now raises the cap
and checks optimality.
