import numpy as np
import sys
from numpy.linalg import norm, solve

np.seterr(all='warn')


def fH(X):
    X = np.array(X).flatten()
    x = X[0]
    y = X[1]
    v = (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 7) ** 2
    return v


def dfH(X):
    X = np.array(X).flatten()
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = 2 * (x ** 2 + y - 11) * (2 * x) + 2 * (x + y ** 2 - 7)
    v[1] = 2 * (x ** 2 + y - 11) + 2 * (x + y ** 2 - 7) * (2 * y)
    return v


def fR(X):
    X = np.array(X).flatten()
    x = X[0]
    y = X[1]
    v = (1 - x) ** 2 + 100 * (y - x ** 2) ** 2
    return v


def dfR(X):
    X = np.array(X).flatten()
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = -2 * (1 - x) + 200 * (y - x ** 2) * (- 2 * x)
    v[1] = 200 * (y - x ** 2)
    return v


def H(X, tol, df):
    X_flat = np.array(X).flatten()
    n = len(X_flat)
    h = 0.1 * tol
    ddf = np.zeros((n, n))
    for i in range(n):
        e_i = np.zeros(n)
        e_i[i] = 1

        for j in range(n):
            e_j = np.zeros(n)
            e_j[j] = 1

            grad_plus = np.array(df(X_flat + h * e_j)).flatten()
            grad_minus = np.array(df(X_flat - h * e_j)).flatten()

            ddf[i, j] = (grad_plus[i] - grad_minus[i]) / (2 * h)
    return ddf


def levenberg_marquardt_search(f, df, x0, tol, alpha0=1.0, v=10.0, mu=0.1):
    neval = 0
    coords = []

    x = np.array(x0, dtype=float).flatten() # Преобразуем начальную точку в одномерный массив
    coords.append(x)

    k = 0
    alpha = alpha0
    f_prev = f(x)
    neval += 1

    kmax = 1000
    deltaX = np.full_like(x, float('inf'))

    while (norm(deltaX) >= tol) and (k < kmax):
        g0 = df(x)
        neval += 1

        if norm(g0) < tol:
            break

        H0 = H(x, tol, df)
        neval += 2 * len(x)

        n = len(x)
        A = H0 + alpha * np.eye(n)

        deltaX = np.linalg.lstsq(A, -g0)[0] # Решаем систему уравнений A * deltaX = -g0 для нахождения направления —
        # разница между новым и текущим значением x (вектор приращения (направления поиска))
        # lstsq (метод наименьших квадратов) — возвращает вектор решения:
        # Если система переопределена (уравнений больше, чем неизвестных) - находит x, минимизирующий ||A * deltaX - (-g0))||^2
        # Если система недоопределена (уравнений меньше, чем неизвестных) - находит x с минимальной нормой ||x||

        x_new = x + deltaX
        f_new = f(x_new)
        neval += 1

        if f_new < f_prev: # a -> 0: шаг приближается к методу ньютона
            alpha = alpha / v
            x = x_new
            f_prev = f_new
            coords.append(x.copy())
        else: # a -> беск-и: шаг приближается к градиентному методу
            alpha = alpha * v

        k += 1

    fmin = f_prev
    xmin = x

    answer_ = [xmin, fmin, neval, coords]
    return answer_