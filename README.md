# svm-smo-from-scratch

A linear support vector machine trained with the simplified SMO algorithm. SMO solves the quadratic
programme two Lagrange multipliers at a time: pick a multiplier that violates the KKT conditions, pick a
second one at random (the "simplified" part), clip the pair to the box and the linear constraint, and
update the bias from whichever multiplier ended up strictly inside the box. The gram matrix is
precomputed, so a sweep costs O(m^2) dot products instead of recomputing them.

## Layout

```
svmlite/svm.py       train (simplified SMO), predict, accuracy, hinge_loss, margin_width
tests/test_svm.py    separable blobs, finite weights, hinge loss, margin versus C, seeds, errors
demo.py              160 overlapping points at three values of C, plus boundary predictions
```

## Run it

```
python3 -m pytest -q
python3 demo.py
```

## Real output

```
160 points, two classes, standard deviation 1.0 and centres 3 apart
       C  accuracy   margin  support   hinge  passes
    0.01     0.981    3.585       55   0.123      58
     1.0     0.975    1.718       16   0.059     104
   100.0     0.963    1.075       23   0.093     200

the pass column is the number of full sweeps; 200 is the iteration cap, and C=100 reaches it
without converging, which is the simplified SMO's known weakness at large C

weights at C=1: [0.944, 0.682], bias -0.485
support vectors: 16 of 160 points

a few predictions on the boundary
  [-2.0, -2.0] -> label -1  score  -3.73
  [0.0, 0.0] -> label -1  score  -0.48
  [2.0, 2.0] -> label 1  score   2.77
  [1.0, -1.0] -> label -1  score  -0.22
```

Tests:

```
......                                                                   [100%]
6 passed in 0.16s
```

## What the numbers say

- The margin widens as C falls: 3.585 at C=0.01, 1.718 at C=1 and 1.075 at C=100. That is the soft-margin
  trade-off working as described, and it is what the test asserts.
- Support vectors go 55, 16, 23 as C rises. The small-C model is wide and uses most of the data; at C=1 it
  keeps 16 of 160 points, which is the sparse solution SMO is supposed to give.
- Accuracy is 0.981, 0.975 and 0.963: it does **not** rise with C here. The C=100 run reaches the
  200-sweep iteration cap without converging, which is the known weakness of the simplified variant at
  large C (the random second multiplier makes progress slow). The pass count is printed so this is visible
  rather than hidden.
- My first version of the test asserted "larger C fits harder" and failed. That claim is not true on this
  data with this solver, so the test now checks the margin property that does hold, and the README says so.

## Limits

- Linear kernel only. The dual formulation is written, so a kernel is a dot-product swap away, but it is
  not implemented and the gram matrix would need recomputing per kernel.
- Simplified SMO with a random second multiplier converges slowly at large C and on badly scaled features.
  Platt's full heuristic (maximal violating pair) would fix both.
- No shrinking, no caching of kernel rows, no probability calibration. Everything is dense Python lists.
- Features are not scaled internally; with wildly different magnitudes the margin and the solver both
  suffer, so standardise first.
