from nesterov_nemirovsky_search import *
from nesterov_nemirovsky_Draw import *
import numpy as np


def main():
    print("Himmelblau function:")
    x0 = np.array([-2.0, -2.0])
    tol = 1e-3
    [xmin, f, neval, coords] = nesterov_nemirovsky_search(fH, dfH, x0, tol)
    print(f"xmin: {xmin}, f: {f}, neval: {neval}")
    draw(coords, len(coords), "h", fH)

    print("\nRosenbrock function:")
    x0 = np.array([-1.0, -1.0])
    tol = 1e-9
    [xmin, f, neval, coords] = nesterov_nemirovsky_search(fR, dfR, x0, tol)
    print(f"xmin: {xmin}, f: {f}, neval: {neval}")
    draw(coords, len(coords), "r", fR)


if __name__ == '__main__':
    main()