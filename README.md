# Trajectory capture planning

Reproduction code for the **shared-fleet benchmark** in *Sequential Distributional
Forecasting and Robust Trajectory Capture Planning*. The first decision positions
a fleet on a road grid. After a signal arrives, each vehicle can serve at most
one target. The proposed single-tree Benders implementation uses capacity-price
cuts and solves the assignment problems jointly.

## Reproduce the timing tables without CPLEX

Use Python 3.10 and run the commands from the repository root in a fresh environment:

```sh
python -m pip install -r requirements.txt
python benchmark/summarize.py
```

This reads the original 2,100 validation runs (100 instances, seven methods,
three repeats). It writes `outputs/reference/paired_timings.csv` and
`outputs/reference/summary.json`. Each instance contributes its median time
over three repeats. For each baseline the reported reduction is
100 times one minus the ratio of the two mean times. The stored records give
61.3% relative to the batch-built MILP and 57.4% relative to the previous
cached Benders implementation. Timings on another machine will differ.

## Run the solvers

Install the Python API for IBM ILOG CPLEX Optimization Studio 22.1.1 in the
same environment. A license that supports the full model sizes is required.
No solver binaries or licenses are distributed here.

```sh
python benchmark/checks.py
python benchmark/study.py validation
python benchmark/summarize.py --local
```

The checks compare small problems against exhaustive enumeration, test the
assignment oracles and price cuts, and verify cache reuse. Validation uses the
archived development results to select the original configuration
(`joint_price_r0`). It regenerates the four instance families using seeds
9101 through 9125 and runs each solver with one thread. New runs go to
`benchmark/`; the new aggregate tables go to `outputs/local/`.

To repeat configuration selection on your hardware, use a separate fresh
checkout and run `python benchmark/study.py development`, then
`python benchmark/study.py validation --retune`. This uses seeds 8101
through 8105 for development. A different configuration can win on other
hardware. Run each phase only once in a working copy to protect its logs.

## Files

- `benchmark/shared.py`: grid, motion forecasts, feasible paths and costs.
- `benchmark/tuned_solver.py`, `modules.py`: direct MILP and Benders baselines.
- `benchmark/solver.py`: joint oracle, initial cuts and batch-built MILP.
- `reference/`: both protocols, 480 development runs, 2,100 validation runs
  and the 120 original synthetic input files in `inputs.zip`. The archive is
  for comparison; no manual extraction is needed to run the benchmark.

These are synthetic benchmarks. The separate single-target study and its
restricted vehicle trajectories are not part of this repository.
