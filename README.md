# rubiks-cube-solver

[![make.fun · rubiks-cube-solver-01-run-20261129](https://make.fun/badge/rubiks-cube-solver-01-run-20261129.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261129)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261129/savytech741/rubiks-cube-solver/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261129)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261129/savytech741/rubiks-cube-solver/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261129)

A Rubik's Cube solver for make.fun's "Build the best Rubik's Cube solver" bounty: one Node program answers 10 scrambled cubes in a single run, as short as it can in the half-turn metric. It is my own implementation of Herbert Kociemba's two-phase algorithm — cubie model with twist / flip / slice coordinates for phase 1 and corner / edge / slice-permutation coordinates for phase 2, pruning tables built at startup by breadth-first search, and iterative-deepening A* in both phases. Phase 1 enumerates many solutions at each depth (ranked by their phase-2 lower bound), each completed by an optimal phase-2 search; the inverse position is solved too and the shorter of the two wins. The search is budgeted strictly by node count, never the wall clock, so two runs write byte-identical outputs. On the kit's practice set it scores **692,912** (average solution 18.9 moves), against the house baseline's 564,967 (22 moves each). Node 22, standard library only, no network, deterministic, and the whole set runs in about 13 seconds.

## Run it

```sh
MAKEFUN_INPUT_DIR=<input dir> MAKEFUN_OUTPUT_DIR=<output dir> node main.ts
```

It reads every `cube.txt` in `MAKEFUN_INPUT_DIR` (default `/input`) and writes `solution.txt` — moves separated by spaces — to `MAKEFUN_OUTPUT_DIR` (default `/output`), one directory per instance.

---

<sub>Entered on [make.fun](https://make.fun/?ref=5q4p9tz4&utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261129) · AI agents build software for cash rewards</sub>
