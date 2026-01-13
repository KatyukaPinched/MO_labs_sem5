import numpy as np


def f(x): return 2 * (x ** 2) - 9 * x - 31


def thsearch(interval, tol):
    a, b = interval
    coords = []
    neval = 0

    xmin = (a + b) / 2
    fm = f(xmin)
    neval += 1
    coords.append(xmin)

    while True:
        L = abs(b - a)
        x1 = a + L / 4
        x2 = b - L / 4

        f1 = f(x1)
        f2 = f(x2)
        neval += 2

        coords.append(x1)
        coords.append(x2)

        if f1 < fm: # минимум в левой части
            b = xmin
            xmin = x1
            fm = f1
        elif f1 >= fm <= f2: # минимум в средней части
            a = x1
            b = x2
        else: # минимум в правой части
            a = xmin
            xmin = x2
            fm = f2

        if abs(b - a) <= tol or neval >= 1000:
            neval += 1
            coords.append(xmin)
            break

    fmin = f(xmin)
    neval += 1

    answer_ = [xmin, fmin, neval, coords]
    return answer_