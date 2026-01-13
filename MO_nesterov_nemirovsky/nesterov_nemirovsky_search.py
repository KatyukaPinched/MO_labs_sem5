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


def nesterov_nemirovsky_search(f, df, x0, tol):
    kmax = 1000
    neval = 0
    coords = []

    x = np.array(x0, dtype=float).flatten() # Преобразуем начальную точку в одномерный массив
    coords.append(x)

    k = 0
    deltaX = np.full_like(x, float('inf'))

    while (norm(deltaX) >= tol) and (k < kmax):
        g0 = df(x)
        neval += 1

        H0 = H(x, tol, df)
        neval += 2 * len(x)

        newton_step = np.linalg.lstsq(H0, -g0)[0] # Решаем систему уравнений H0 * deltaX = -g0 для нахождения направления —
        # разница между новым и текущим значением x (вектор приращения (направления поиска))
        # lstsq (метод наименьших квадратов) — возвращает вектор решения:
        # Если система переопределена (уравнений больше, чем неизвестных) - находит x, минимизирующий ||H0 * deltaX - (-g0))||^2
        # Если система недоопределена (уравнений меньше, чем неизвестных) - находит x с минимальной нормой ||x||

        # декремент
        # dek = sqrt(g_k^T * H_k^(-1) * g_k)
        # Так как newton_step = -H_k^(-1) * g_k, то H_k^(-1) * g_k = -newton_step
        # Поэтому g_k^T * H_k^(-1) * g_k = -g_k^T * newton_step
        dek = -np.dot(g0, newton_step) # где dek = подкоренное выражение = (g_0^T)*(H_0^(-1))*g_0
        # скалярное произведение двух массивов

        if dek < 0:
            # Если гессиан не положительно определен, используем шаг Ньютона с полным шагом
            delta_k = 0
        else:
            delta_k = np.sqrt(dek)

        if delta_k <= 0.25:
            alpha_k = 1.0
        else:
            alpha_k = 1.0 / (1.0 + delta_k)

        deltaX = alpha_k * newton_step # норма (длина) вектора шага
        x = x + deltaX

        coords.append(x)
        k += 1

    fmin = f(x)
    xmin = x

    answer_ = [xmin, fmin, neval, coords]
    return answer_