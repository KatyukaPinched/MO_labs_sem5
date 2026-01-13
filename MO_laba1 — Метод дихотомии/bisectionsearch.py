import numpy as np


def f(x): return 2 * (x ** 2) - 9 * x - 31


def df(x): return 4 * x - 9


def bsearch(interval, tol):
    a, b = interval
    coords = []
    neval = 0

    while True:
        xmin = (a + b) / 2
        coords.append(xmin)
        L = b - a
        g = df(xmin)
        neval += 1

        if abs(L) < tol and abs(g) < tol:
            neval += 1
            break

        if neval >= 1000:
            break

        if g > 0:
            b = xmin
        else:
            a = xmin

    fmin = f(xmin)
    neval += 1

    answer_ = [xmin, fmin, neval, coords]
    return answer_