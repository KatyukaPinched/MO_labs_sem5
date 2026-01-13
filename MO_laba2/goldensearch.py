import numpy as np
def f(x): return (x - 3) ** 2 - 3 * x + x ** 2 - 40

def gsearch(interval, tol):
    a, b = interval
    coord = []
    neval = 2
    fi = (1 + 5 ** 0.5) / 2
    L = b - a

    lam = b - L / fi # вычисление точки слева от центра
    mu = a + L / fi # вычисление точки справа от центра
    f_lam = f(lam)
    f_mu = f(mu)

    coord.append([lam, mu, a, b])

    while abs(L) > tol:
        if f_lam > f_mu: # если минимум находится в правой части интервала [lam, b]
            a = lam
            f_lam = f_mu
            L = b - a
            lam = mu
            mu = a + L/fi
            f_mu = f(mu)
        else: # если минимум находится в левой части интервала [a, mu]
            b = mu
            f_mu = f_lam
            L = b - a
            mu = lam
            lam = b - L/fi
            f_lam = f(lam)

        neval += 1
        coord.append([lam, mu, a, b])

    if f_lam < f_mu: # выбор точки с наименьшим значением функции
        xmin = lam
        fmin = f_lam
    else:
        xmin = mu
        fmin = f_mu

    answer_ = [xmin, fmin, neval, coord]
    return answer_