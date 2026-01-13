import numpy as np
import sys
from numpy.linalg import norm


def fH(X):
    x = X[0]
    y = X[1]
    v = (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 7) ** 2
    return v


def dfH(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = 2 * (x ** 2 + y - 11) * (2 * x) + 2 * (x + y ** 2 - 7)
    v[1] = 2 * (x ** 2 + y - 11) + 2 * (x + y ** 2 - 7) * (2 * y)

    return v


def fR(X):
    x = X[0]
    y = X[1]
    v = (1 - x) ** 2 + 100 * (y - x ** 2) ** 2
    return v


def dfR(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = -2 * (1 - x) + 200 * (y - x ** 2) * (- 2 * x)
    v[1] = 200 * (y - x ** 2)
    return v


def zoom(phi, dphi, alo, ahi, c1, c2):
    j = 1
    jmax = 1000
    while j < jmax:
        a = cinterp(phi, dphi, alo, ahi)
        if phi(a) > phi(0) + c1 * a * dphi(0) or phi(a) >= phi(alo):
            ahi = a
        else:
            if abs(dphi(a)) <= -c2 * dphi(0):
                return a  # a is found
            if dphi(a) * (ahi - alo) >= 0:
                ahi = alo
            alo = a
        j += 1
    return a


def cinterp(phi, dphi, a0, a1):
    if np.isnan(dphi(a0) + dphi(a1) - 3 * (phi(a0) - phi(a1))) or (a0 - a1) == 0:
        a = a0
        return a

    d1 = dphi(a0) + dphi(a1) - 3 * (phi(a0) - phi(a1)) / (a0 - a1)
    if np.isnan(np.sign(a1 - a0) * np.sqrt(d1 ** 2 - dphi(a0) * dphi(a1))):
        a = a0
        return a
    d2 = np.sign(a1 - a0) * np.sqrt(d1 ** 2 - dphi(a0) * dphi(a1))
    a = a1 - (a1 - a0) * (dphi(a1) + d2 - d1) / (dphi(a1) - dphi(a0) + 2 * d2)

    return a


def wolfesearch(f, df, x0, p0, amax, c1, c2):
    a = amax
    aprev = 0
    phi = lambda x: f(x0 + x * p0)
    dphi = lambda x: np.dot(p0.T, df(x0 + x * p0))

    phi0 = phi(0)
    dphi0 = dphi(0)
    i = 1
    imax = 1000
    while i < imax:
        if (phi(a) > phi0 + c1 * a * dphi0) or ((phi(a) >= phi(aprev)) and (i > 1)):
            a = zoom(phi, dphi, aprev, a, c1, c2)
            return a

        if abs(dphi(a)) <= -c2 * dphi0:
            return a  # a is found already

        if dphi(a) >= 0:
            a = zoom(phi, dphi, a, aprev, c1, c2)
            return a

        a = cinterp(phi, dphi, a, amax)
        i += 1

    return a


def L_BFGSsearch(f, df, x0, tol, m=10):
    kmax = 1000
    c1 = tol
    c2 = 0.1
    amax = 3

    x = np.array(x0, dtype=float).flatten() # преобразование входного вектора в одномерный массив
    coords = [x.copy()]
    k = 0
    neval = 0

    # Хранилище для m последних пар (d, y, gamma)
    d_list = []  # разности точек
    y_list = []  # разности градиентов
    gamma_list = []  # 1/(y^T*d)

    g = df(x).flatten()
    neval += 1

    while (norm(g) >= tol) and (k < kmax):
        if k == 0 or len(d_list) == 0:
            p = -g # на первой итерации используем градиентный спуск
        else:
            q = g.copy()

            # Обратный цикл
            alpha = np.zeros(len(d_list))
            for i in range(len(d_list) - 1, -1, -1):
                alpha[i] = gamma_list[i] * np.dot(d_list[i], q)
                q = q - alpha[i] * y_list[i]

            delta = np.dot(d_list[-1], y_list[-1]) / np.dot(y_list[-1], y_list[-1]) # приближение обратного гессиана
            z = delta * q

            # Прямой цикл
            for i in range(len(d_list)):
                beta = gamma_list[i] * np.dot(y_list[i], z)
                z = z + (alpha[i] - beta) * d_list[i]

            p = -z

        alpha_val = wolfesearch(f, df, x, p, amax, c1, c2)

        x_new = x + alpha_val * p
        g_new = df(x_new).flatten()
        neval += 1

        d = x_new - x
        y = g_new - g

        # Обновление хранилища пар
        d_dot_y = np.dot(d, y)

        if abs(d_dot_y) > 1e-10: # условие кривизны — обеспечивает положительную определенность приближения Гессиана
            gamma = 1.0 / d_dot_y

            # Добавляем новую пару
            d_list.append(d.copy())
            y_list.append(y.copy())
            gamma_list.append(gamma)

            # удаляется самая старая пара
            if len(d_list) > m:
                d_list.pop(0)
                y_list.pop(0)
                gamma_list.pop(0)

        x = x_new
        g = g_new
        k += 1
        coords.append(x.copy())

    xmin = x
    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coords]
    return answer_