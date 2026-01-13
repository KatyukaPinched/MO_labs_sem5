from trust_areas_search import *
import numpy as np
from trust_areas_draw import *


def main():
    print("Himmelblau function (Trust Region Method):")
    x0 = np.array([[2.0], [2.0]])
    tol = 1e-6
    [xmin, f, neval, coords] = trust_areas_search(fH, dfH, x0, tol)  # функция Химмельблау
    print("Minimum found at:", xmin)
    print("Function value:", f)
    print("Number of iterations:", neval)
    draw(coords, len(coords), fH, "h")

    print("\nRosenbrock function (Trust Region Method):")
    x0 = np.array([[-1], [-1]])
    tol = 1e-6
    [xmin, f, neval, coords] = trust_areas_search(fR, dfR, x0, tol)  # функция Розенброка
    print("Minimum found at:", xmin)
    print("Function value:", f)
    print("Number of iterations:", neval)
    draw(coords, len(coords), fR, "r")


if __name__ == '__main__':
    main()