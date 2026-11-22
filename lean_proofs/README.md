# Lean formalization of SignMuon and the EF21 methods

This Lean 4 library accompanies [SignMuon, MuonSign, and the Role of Error Feedback](../aaai_article/).

## Correspondence with the paper

- Scaled-sign error identity and contractivity. [Compression](EF21Muon/Compression/)
- Divergence of SignMuon, MuonUSign, MuonSign, and constant-step EF21-SignMuon (Theorems 1–4). [Divergence](EF21Muon/Divergence/)
- Convergence of EF21-MuonUSign and EF21-MuonSign with EMA and Nesterov momentum. [Distributed](EF21Muon/Distributed/), [Nesterov](EF21Muon/Nesterov/)
- Fixed-momentum bounds for prescribed learning-rate schedules, including the multilayer setting. [Experiments](EF21Muon/Experiments/)

The [theorem map](PAPER_AUDIT.md#results-checked) links paper statements to Lean.
See the [audit](PAPER_AUDIT.md) for assumptions and coverage, [results](RESULTS.md) for
bounds and constants, and [random signs at zero](RANDOM_TIES.md) for the stochastic
tie convention. The appendix’s separate failure-to-reach-stationarity example
has a [Python certificate](../research/ef21_signmuon_vanishing_steps.py).

## Build and verify

Install Python 3, Git, and [Elan](https://github.com/leanprover/elan#installation).
Run the checker from the repository root.

```sh
python lean_proofs/scripts/check.py --fetch-cache
```

The checker builds the library, runs the [axiom audit](Audit.lean), and checks
the dependency pins. Omit `--fetch-cache` if Mathlib’s cache is already available.
Add `--comparator` to compare the 45 frozen statements and replay their proofs
with the LongTails Comparator.

- [Verification tools](scripts/README.md) and [Comparator record](comparator/VERIFICATION.json)
- [Lean toolchain](lean-toolchain) and [dependency pins](lake-manifest.json)
- [CI workflow](../.github/workflows/lean.yml) and [MIT license](LICENSE)
