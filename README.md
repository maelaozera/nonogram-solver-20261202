# Nonogram Solver

A single-file Node 22 program (`main.ts`, plain JavaScript) that solves a
whole set of nonogram puzzles in one run.

Method: exact line solving by dynamic programming over block placements,
propagated to a fixed point; then full probing (every unknown cell tried
both ways); then depth-first search branching on the most constrained line.
All budgets are counted in line solves, never in wall-clock time, so two
runs write identical bytes.

Run locally against the practice set:

```
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

It reads `/input/<id>/puzzle.txt` (or `MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `MAKEFUN_OUTPUT_DIR`), one `#`/`.` grid
per puzzle, smallest puzzles first.
