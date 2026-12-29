"""Two blobs with overlap: accuracy, margin, support vectors and hinge loss at three values of C."""
import random

from svmlite import accuracy, hinge_loss, margin_width, train

rng = random.Random(0)
rows, labels = [], []
for _ in range(80):
    rows.append([rng.gauss(1.5, 1.0), rng.gauss(1.5, 1.0)])
    labels.append(1)
    rows.append([rng.gauss(-1.5, 1.0), rng.gauss(-1.5, 1.0)])
    labels.append(-1)

print(f"{len(rows)} points, two classes, standard deviation 1.0 and centres 3 apart")
print(f"  {'C':>6} {'accuracy':>9} {'margin':>8} {'support':>8} {'hinge':>7} {'passes':>7}")
for C in (0.01, 1.0, 100.0):
    model = train(rows, labels, C=C, max_iterations=200)
    print(f"  {C:>6} {accuracy(model, rows, labels):>9.3f} {margin_width(model):>8.3f} "
          f"{len(model['support_vectors']):>8} {hinge_loss(model, rows, labels):>7.3f} {model['iterations']:>7}")

print()
print("the pass column is the number of full sweeps; 200 is the iteration cap, and C=100 reaches it")
print("without converging, which is the simplified SMO's known weakness at large C")
print()
best = train(rows, labels, C=1.0)
print(f"weights at C=1: {[round(w, 3) for w in best['weights']]}, bias {best['bias']:.3f}")
print(f"support vectors: {len(best['support_vectors'])} of {len(rows)} points")
print()
print("a few predictions on the boundary")
for point in ([-2.0, -2.0], [0.0, 0.0], [2.0, 2.0], [1.0, -1.0]):
    score = sum(w * x for w, x in zip(best["weights"], point)) + best["bias"]
    print(f"  {point} -> label {1 if score > 0 else -1}  score {score:6.2f}")
