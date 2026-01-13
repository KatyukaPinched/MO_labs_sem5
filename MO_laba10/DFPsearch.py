import numpy as np
import sys
from numpy.linalg import norm


# np.seterr(divide='ignore', invalid='ignore')


# F_HIMMELBLAU is a Himmelblau function
# 	v = F_HIMMELBLAU(X)
#	INPUT ARGUMENTS:
#	X - is 2x1 vector of input variables
#	OUTPUT ARGUMENTS:
#	v is a function value
def fH(X):
    x = X[0]
    y = X[1]
    v = (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 7) ** 2
    return v


# DF_HIMMELBLAU is a Himmelblau function derivative
# 	v = DF_HIMMELBLAU(X)
#	INPUT ARGUMENTS:
#	X - is 2x1 vector of input variables
#	OUTPUT ARGUMENTS:
#	v is a derivative function value

def dfH(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = 2 * (x ** 2 + y - 11) * (2 * x) + 2 * (x + y ** 2 - 7)
    v[1] = 2 * (x ** 2 + y - 11) + 2 * (x + y ** 2 - 7) * (2 * y)

    return v


# F_ROSENBROCK is a Rosenbrock function
# 	v = F_ROSENBROCK(X)
#	INPUT ARGUMENTS:
#	X - is 2x1 vector of input variables
#	OUTPUT ARGUMENTS:
#	v is a function value

def fR(X):
    x = X[0]
    y = X[1]
    v = (1 - x) ** 2 + 100 * (y - x ** 2) ** 2
    return v


# DF_ROSENBROCK is a Rosenbrock function derivative
# 	v = DF_ROSENBROCK(X)
#	INPUT ARGUMENTS:
#	X - is 2x1 vector of input variables
#	OUTPUT ARGUMENTS:
#	v is a derivative function value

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
    dphi = lambda x: np.dot(p0.transpose(), df(x0 + x * p0))

    phi0 = phi(0)
    dphi0 = dphi(0)
    i = 1
    imax = 1000
    while i < imax:
        if (phi(a) > phi0 + c1 * a * phi0) or ((phi(a) >= phi(aprev)) and (i > 1)):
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


def dfpsearch(f, df, x0, tol):
    kmax = 1000
    c1 = tol
    c2 = 0.1
    amax = 3

    n = len(x0)
    H = np.eye(n)  # начинаем с единичной матрицы, как обычный градиентный спуск
    x = x0.copy()
    coords = [x.copy()]
    k = 0
    neval = 0

    g = df(x)
    neval += 1

    while (norm(g) >= tol) and (k < kmax):
        # Направление поиска: если H = I — градиентный спуск, если H = (grad^f)^(-1) — метод Ньютона
        p = -H.dot(g)

        # Линейный поиск с условиями Вульфа
        alpha = wolfesearch(f, df, x, p, amax, c1, c2)

        # Обновление точки
        x_new = x + alpha * p
        g_new = df(x_new)
        neval += 1

        # разности
        d = (x_new - x).flatten()
        y = (g_new - g).flatten()

        # Обновление матрицы DFP
        d_dot_y = np.dot(d, y) # положительная определённость H
        if abs(d_dot_y) > 1e-10:
            # # DFP — H_(k+1) = H_k - (H_k*y*y^T*H_k)/(y^T*H_k*y) + (d*d^T)/(d^T*y)
            # gamma = 1.0 / d.dot(y) # 1/(s^T*y) - коэффициент для обновления
            # Hy = H.dot(y)
            # H = H - np.outer(Hy, Hy) / y.dot(Hy) + gamma * np.outer(d, d)

            # BFGS — H_(k+1) = (I - gamma*d*y^T)*H*(I - gamma*y*d^T) + gamma*d*d^T
            gamma = 1.0 / d_dot_y
            I = np.eye(n)
            term1 = I - gamma * np.outer(d, y)
            term2 = I - gamma * np.outer(y, d)
            H = np.dot(np.dot(term1, H), term2) + gamma * np.outer(d, d)

        x = x_new
        g = g_new
        k += 1
        coords.append(x.copy())

    xmin = x
    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coords]
    return answer_
