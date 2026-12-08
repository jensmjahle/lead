# Winter analysis and run chains

- `analyze_winter.py`: loads `outputs/eval/<run>/results.jsonl`, first-valid-attempt scoring (TickRuntime = driving outcome), paired route bootstrap (`boot_ci`), infraction totals, scenario lookup. Copied from `~/master/analysis/` on vc05, where the jobs import it from.
- `plot_v45.py`: figures for the v4.5 2x2 experiment (`v45_2x2_bars`, `v45_effects_forest`, `v45_infractions`), e.g. `python scripts/winter/analysis/plot_v45.py --out-dir figures/v45`.
- `plot_per_scenario.py`: per-scenario DS of the clear baseline over 3 seeds (`b2d_per_scenario`), first-valid-attempt scoring.
- `jobs/`: relay analysis jobs that produced the reported numbers. 910/911: v4.5 results 2026-10-28. 957: v4.5 after the 7200 s re-run (final, 2026-12-06). 962: TickRuntime check. 968: stale-mask sensitivity. They expect to run from `~/master/analysis` on vc05.
- `results/`: per-route driving scores written by the jobs.
- `../chains/`: the evaluation queues run on vc05 (`snow_v45_1023.sh` = v4.5 full 2x2, `rerun_7200_1203.sh` = re-run of timed-out routes).
