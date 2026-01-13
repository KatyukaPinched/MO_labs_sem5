import numpy as np
import sys
from numpy.linalg import norm


def goldensectionsearch(f, interval, tol):
    a, b = interval
    coord = []
    neval = 2
    fi = (1 + 5 ** 0.5) / 2
    L = b - a

    lam = b - L / fi
    mu = a + L / fi
    f_lam = f(lam)
    f_mu = f(mu)

    coord.append([lam, mu, a, b])

    while abs(L) > tol:
        if f_lam > f_mu:
            a = lam
            f_lam = f_mu
            L = b - a
            lam = mu
            mu = a + L / fi
            f_mu = f(mu)
        else:
            b = mu
            f_mu = f_lam
            L = b - a
            mu = lam
            lam = b - L / fi
            f_lam = f(lam)

        neval += 1
        coord.append([lam, mu, a, b])

    if f_lam < f_mu:
        xmin = lam
        fmin = f_lam
    else:
        xmin = mu
        fmin = f_mu

    answer_ = [xmin, fmin, neval]
    return answer_

def fR(X):
    x = X[0]
    y = X[1]
    v = (1 - x) ** 2 + 100 * (y - x ** 2) ** 2
    return v

def dfR(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = -2 * (1 - x) - 400 * x * (y - x ** 2)
    v[1] = 200 * (y - x ** 2)
    return v


def bbsearch(f, df, x0, tol):

    neval = 0
    x0 = np.array(x0, dtype=np.float64).flatten()
    coords = []
    coords.append(x0.copy())

    f1dim = lambda alpha: f(x0 - alpha * df(x0)) # поиск оптимального шага вдоль направления антиградиента
    # f1dim(alpha) показывает, как меняется значение f при движении вдоль df(x0)
    # хотим минимизировать функцию, но метод золотого сечения работает только с одномерными функциями
    # фиксируем направление поиска x0 и оставляем свободным только шаг вдоль этого направления — "срез" многомерной функции вдоль направления спуска df(x0)

    alpha = goldensectionsearch(f1dim, [0, 1], tol)[0]

    D = 0.1
    kmax = 1000

    xmin = x0 - alpha * df(x0)
    deltaX = xmin - x0
    coords.append(xmin)
    neval += 1

    while (norm(deltaX) >= tol) and (neval < kmax):
        x_prev = x0
        x0 = xmin
        dg = df(xmin) - df(x_prev)

        # numerator = np.dot(deltaX.flatten(), deltaX.flatten()) # — 1
        # denominator = np.dot(deltaX.flatten(), dg.flatten()) # — 1
        numerator = np.dot(deltaX.flatten(), dg.flatten()) # — 2
        denominator = np.dot(dg.flatten(), dg.flatten()) # — 2

        if abs(denominator) < 1e-12:
            alpha = D / norm(df(xmin))
        else:
            alpha = numerator / denominator
            ak_stab = D / norm(df(xmin))
            alpha = min(alpha, ak_stab)

        xmin = x0 - alpha * df(x0)
        deltaX = xmin - x0
        coords.append(xmin.copy())
        neval += 1

    answer_ = [xmin, f(xmin), neval, coords]
    return answer_
