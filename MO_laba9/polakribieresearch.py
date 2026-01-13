import numpy as np
import sys
from numpy.linalg import norm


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
            return a

        if dphi(a) >= 0:
            a = zoom(phi, dphi, a, aprev, c1, c2)
            return a

        a = cinterp(phi, dphi, a, amax)
        i += 1

    return a


def prsearch(f, df, x0, tol):
    kmax = 1000
    c1 = tol
    c2 = 0.1
    amax = 3 # Максимальный шаг для линейного поиска
    coords = []
    neval = 0

    x = x0.copy()
    g0 = df(x)
    neval += 1
    p = -g0
    k = 0
    coords.append(x.copy())

    while (norm(g0) >= tol) and (k < kmax):

        a = wolfesearch(f, df, x, p, amax, c1, c2) # Линейный поиск с условиями Вульфа
        neval += 1
        x = x + a * p
        g1 = df(x)
        neval += 1
        g0_flat = g0.flatten()
        g1_flat = g1.flatten()
        p_flat = p.flatten()

        # Флетчер-Ривз
        numerator = np.dot(g1_flat, g1_flat) # квадрат евклидовой нормы
        denominator = np.dot(g0_flat, g0_flat)
        # # Полак-Рибьер
        # numerator = np.dot(g1_flat, g1_flat - g0_flat)
        # denominator = np.dot(g0_flat, g0_flat)
        # # Хестенес-Штифель
        # numerator = -np.dot(g1_flat, g1_flat - g0_flat)
        # denominator = np.dot(p_flat, g1_flat - g0_flat)
        # # Дай-Юан
        # numerator = -np.dot(g1_flat, g1_flat)
        # denominator = np.dot(p_flat, g1_flat - g0_flat)

        if abs(denominator) < 1e-12:
            beta = 0
        else:
            beta = numerator / denominator # Эта формула измеряет, насколько изменился градиент,
            # и использует эту информацию для построения нового направления поиска
            # beta отвечает за баланс между:
            # новым направлением спуска -g1
            # памятью о прошлом направлении p

        p = -g1 + beta * p # направление наискорейшего спуска + история предыдущих направлений
        g0 = g1
        coords.append(x.copy())
        k += 1

    xmin = x
    fmin = f(x)
    answer_ = [xmin, fmin, neval, coords]
    return answer_
