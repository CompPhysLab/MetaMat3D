# Legacy vs current NumPy benchmarks

Run all comparable interaction models and solvers for sizes 2-5:

```powershell
python benchmarks_legacy_vs_new/benchmark.py
```

The benchmark compares:

- `quasistatic` / `Mie_False`
- `full_retarded` / `Mie_True`
- `straight` and `fast`
- legacy implementations from `Code/`
- current NumPy implementations from `src/metamaterial/`

Legacy `Mie_True` calculations use `Code/Retr_matrix_patched.py`, which
corrects orientation mapping. The benchmark records elapsed solve time,
Peak Windows working-set delta, and relative L2 error between the two NumPy
solutions. Each case runs in a fresh process; memory is measured from the
OS `PeakWorkingSetSize` after a baseline is taken following module imports.

Useful options:

```powershell
python benchmarks_legacy_vs_new/benchmark.py --sizes 2 3 --frequencies 2 --repeats 3
python benchmarks_legacy_vs_new/benchmark.py --models quasistatic --methods fast
```

Create four log-log plots for solve time and four for peak memory:

```powershell
python benchmarks_legacy_vs_new/plot_results.py
```

Plots are saved as PNG files to `benchmarks_legacy_vs_new/plots/`.
