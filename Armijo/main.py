from armijo_search import *
import numpy as np
from armijo_Draw import *


def main():
    print("Himmelblau function:")
    x0 = np.array([[2.0], [2.0]])
    tol = 1e-3
    [xmin, f, neval, coords] = armijo_search(fH, dfH, x0, tol)
    print(xmin, f, neval)
    draw(coords, len(coords), "h", fH, x_limits=(0, 10), y_limits=(0, 10))

    print("Rosenbrock function:")
    x0 = np.array([[1.0], [1.0]])
    tol = 1e-9
    [xmin, f, neval, coords] = armijo_search(fR, dfR, x0, tol)
    print(xmin, f, neval)
    draw(coords, len(coords), "r", fR, x_limits=(0, 10), y_limits=(0, 10))


if __name__ == '__main__':
    main()
