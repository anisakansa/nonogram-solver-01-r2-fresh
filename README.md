[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/anisakansa/nonogram-solver-01-r2-fresh/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/anisakansa/nonogram-solver-01-r2-fresh/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram Solver — R2 (fresh build)

A nonogram solver written from scratch for the
[make.fun bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202):
exact line solving by forward/backward placement DP, propagated to a fixed
point, root probing (trial values that contradict are ruled out, agreement
cells are kept), then depth-first search branching on whole lines (fewest
placements first) or on the most balanced cell of the most constrained line.

Deterministic: every budget is counted in work units (line solves / search
nodes), never wall-clock or random. Reads `MAKEFUN_INPUT_DIR`, writes
`MAKEFUN_OUTPUT_DIR`. Node 22, no dependencies, no network.

Measured locally (grade-local, `--driver process`): practice set **600,000**
(i001–i006 solved), fresh drawn sets 500,000–600,000, two runs byte-identical,
~10 s per run against the 60 s wall.
