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


def sdsearch(f, df, x0, tol):

    kmax = 1000
    neval = 0
    coords = []
    x = x0
    deltaX = [np.inf, np.inf] # измеряет изменение положения между итерациями

    while (norm(deltaX) >= tol) and (neval < kmax):
        coords.append(x)

        p = -df(x) # в методе наискорейшего спуска с точным линейным поиском направления соседних шагов становятся ортогональными
        neval += 1

        if norm(p) < 1e-12: # измеряет крутизну склона (величину градиента)
            # Без этой проверки алгоритм мог бы выполнять дополнительные итерации, даже когда уже достиг точки, где дальнейшее улучшение невозможно из-за малости градиента.
            # Работает как "страховка" против лишних итераций в почти плоских областях
            break

        f1dim = lambda alpha: f(x + alpha * p) # Эта лямбда создает функцию, которая: //// f1dim(alpha) показывает, как меняется значение f при движении вдоль p (Фиксируем точку x и направление p)
        #Вход: параметр alpha (шаг)
        #Выход: значение многомерной функции f в точке x + alpha * p
        # По сути: "срез" многомерной функции вдоль направления спуска p

        # хотим минимизировать функцию, но метод золотого сечения работает только с одномерными функциями
        # поэтому "превращаем" многомерную задачу в одномерную, фиксируя направление поиска и оставляя свободным только шаг вдоль этого направления.

        interval = [0, 1] # интервал [0, 1] работает как нормализация - мы ищем оптимальную долю от полного градиентного шага
        # Для достаточно гладких функций и малых шагов антиградиентное направление гарантирует убывание функции.
        # Интервал [0, 1] обеспечивает, что мы не уйдем слишком далеко, где квадратичная аппроксимация может нарушиться.

        res = goldensectionsearch(f1dim, interval, tol) # Вместо поиска в многомерном пространстве ищем в одномерном направлении оптимальный шаг —
        # находит минимум одномерной функции f1dim на интервале [0, 1]
        alpha = res[0]

        x_0 = x + alpha * p
        deltaX = x_0 - x
        x = x_0
        neval += 1 # Учитываем вызов функции в goldensectionsearch

    xmin = x
    fmin = f(xmin)
    coords.append(xmin)

    answer_ = [xmin, fmin, neval, coords]
    return answer_
