# Verification tools

## Universal checker

Run the [build and axiom audit](../README.md#build-and-verify) from the repository root.

## LongTails Comparator

```sh
python lean_proofs/scripts/check.py --comparator
```

Run `python lean_proofs/scripts/comparator.py` for the standalone audit.
It compares proofs against the [frozen reference](../comparator/Reference.lean.in)
and replays them in Lean. It builds trusted repository sources.
The report defaults to `.comparator/report.json` and can be set with `--report PATH`.

Run `python lean_proofs/scripts/test_comparator.py` to test acceptance of a
valid proof and rejection of a statement mismatch or unapproved axiom.

## Bound calculator

```sh
python lean_proofs/scripts/compare_bounds.py --rows 32 --cols 32 --beta 0.1
```

See [results and scope](../RESULTS.md) for the bounds.
