import numpy as np

def f(x): return x**2 -  10*np.cos(0.3*np.pi*x) - 20
def df(x): return 2*x + 3*np.pi*np.sin(0.3*np.pi*x)

def msearch(interval,tol):
    a, b = interval
    coords = []
    neval = 0

    x0 = a
    x1 = b
    x2 = (a + b) / 2

    g0 = df(x0)
    g1 = df(x1)
    g2 = df(x2)
    neval += 3

    k = 0
    coords.append([x2, x0, x1])

    while np.abs(g2) > tol and np.abs(x1 - x0) > tol and k < 100:
        g01 = (g1 - g0) / (x1 - x0) if x1 != x0 else 0
        g12 = (g2 - g1) / (x2 - x1) if x2 != x1 else 0
        g02 = (g2 - g0) / (x2 - x0) if x2 != x0 else 0

        # вместо решения системы уравнений — разделенные разности
        g012 = (g12 - g01) / (x2 - x0) if x2 != x0 else 0 # вторая разность (аналог второй производной)

        w = g12 + g02 - g01

        discriminant = w ** 2 - 4 * g2 * g012

        if discriminant < 0: # если дискриминант отрицательный, используем метод секущих (как запасной вариант)
            if g1 != g0:
                x3 = x1 - g1 * (x1 - x0) / (g1 - g0)
            else:
                x3 = (x0 + x1) / 2
        else: # если дискриминант неотрицательный, вычисляем квадратный корень
            sqrt_disc = np.sqrt(discriminant)
            # знаменатели по формуле Мюллера
            d_plus = w + sqrt_disc
            d_minus = w - sqrt_disc

            if np.abs(d_minus) < np.abs(d_plus):
                x3 = x2 - 2 * g2 / d_plus
            else:
                x3 = x2 - 2 * g2 / d_minus

        g3 = df(x3)
        neval += 1

        x0, x1, x2 = x1, x2, x3
        g0, g1, g2 = g1, g2, g3

        if g0 * g2 < 0: # корень находится между x0 и x2
            if x0 < x2:
                a, b = x0, x2
            else:
                a, b = x2, x0
        elif g1 * g2 < 0: # корень находится между x1 и x2
            if x1 < x2:
                a, b = x1, x2
            else:
                a, b = x2, x1

        k += 1
        coords.append([x2, a, b])

    xmin = x2
    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coords]
    return answer_