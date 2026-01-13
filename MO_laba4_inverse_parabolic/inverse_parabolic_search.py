import numpy as np

def f(x): return x**2 -  10*np.cos(0.3*np.pi*x) - 20
def df(x): return 2*x + 3*np.pi*np.sin(0.3*np.pi*x)

def isearch(interval,tol):
    a, b = interval
    coords = []
    neval = 0

    x2 = a
    x1 = (a + b) / 2
    x0 = b

    g2 = df(x2)
    g1 = df(x1)
    g0 = df(x0)
    neval += 3

    # начальное приближение - средняя точка
    x_current = x1
    g_current = g1
    coords.append([x_current, a, b])

    while (np.abs(g_current) > tol) and (np.abs(b - a) > tol):

        numerator = (x1 - x2) * (g2 - g1)
        denominator = g2 - 2 * g1 + g0

        if np.abs(denominator) < 1e-12:
            # Если знаменатель близок к нулю, используем метод секущих
            if np.abs(g1 - g2) > 1e-12:
                # Секущая между x_{n-1} и x_{n-2}
                x_new = x1 - g1 * (x1 - x2) / (g1 - g2)
            elif np.abs(g0 - g1) > 1e-12:
                # Секущая между x_n и x_{n-1}
                x_new = x0 - g0 * (x0 - x1) / (g0 - g1)
            else:
                # Все производные равны, используем середину интервала
                x_new = (a + b) / 2
        else:
            # Применяем формулу обратной параболической интерполяции
            x_new = x2 + numerator / denominator

        # Проверяем, чтобы новая точка была внутри текущего интервала
        # Если выходит за пределы, используем метод секущих
        if x_new < a or x_new > b:
            # Используем метод секущих между точками с разными знаками производной
            if g2 * g1 < 0:  # знак меняется между x_{n-2} и x_{n-1}
                if np.abs(g1 - g2) > 1e-12:
                    x_new = x1 - g1 * (x1 - x2) / (g1 - g2)
                else:
                    x_new = (x2 + x1) / 2
            elif g1 * g0 < 0:  # знак меняется между x_{n-1} и x_n
                if np.abs(g0 - g1) > 1e-12:
                    x_new = x0 - g0 * (x0 - x1) / (g0 - g1)
                else:
                    x_new = (x1 + x0) / 2
            else:
                # Не нашли смены знака, используем середину интервала
                x_new = (a + b) / 2

        g_new = df(x_new)
        neval += 1

        x2 = x1
        g2 = g1

        x1 = x0
        g1 = g0

        x0 = x_new
        g0 = g_new

        points = sorted([(x2, g2), (x1, g1), (x0, g0)], key=lambda p: p[0]) # Сортируем точки по возрастанию x

        # Ищем соседние точки, где производная меняет знак
        for i in range(len(points) - 1):
            if points[i][1] * points[i + 1][1] <= 0:
                # Нашли интервал [a, b], содержащий корень
                a = min(points[i][0], points[i + 1][0])
                b = max(points[i][0], points[i + 1][0])
                break
        else:
            a = min(points[0][0], points[1][0], points[2][0])
            b = max(points[0][0], points[1][0], points[2][0])

        x_current = x0
        g_current = g0

        coords.append([x_current, a, b])

    xmin = x_current
    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coords]
    return answer_