import numpy as np

def f(x): return x ** 2 - 10 * np.cos(0.3 * np.pi * x) - 20
def df(x): return 2 * x + 3 * np.pi * np.sin(0.3 * np.pi * x)
def ddf(x): return 2 + 0.9 * (np.pi ** 2) * np.cos(0.3 * np.pi * x)


def nsearch(tol, x0):

    neval = 0
    coords = []
    x = x0
    coords.append(x)
    max_iter = 1000

    while np.abs(df(x)) > tol:
        x = x - 0.1*df(x) / ddf(x)
        coords.append(x)
        neval += 3

        if len(coords) >= max_iter:
            break

    xmin = x
    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coords]
    return answer_