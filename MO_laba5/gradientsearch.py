import numpy as np
import sys
from numpy.linalg import norm

def f(X):
    x = X[0]
    y = X[1]
    v = (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 7) ** 2
    return v

def df(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = 2 * (x ** 2 + y - 11) * (2 * x) + 2 * (x + y ** 2 - 7)
    v[1] = 2 * (x ** 2 + y - 11) + 2 * (x + y ** 2 - 7) * (2 * y)
    return v


def grsearch(x0, tol):
    coords = []
    al = 0.01
    kmax = 1000
    neval = 0
    x = x0
    deltaX = [np.inf, np.inf]

    while (norm(deltaX) >= tol) and (neval < kmax):
        coords.append(x)
        g = -df(x0)
        x = x0 + al * g
        deltaX = x - x0
        x0 = x
        neval += 1

    coords.append(x0)
    xmin = x
    fmin = f(xmin)

    answer_ = [xmin, fmin, neval, coords]
    return answer_
