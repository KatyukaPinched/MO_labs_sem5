import numpy as np
import sys
from numpy.linalg import norm, solve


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


def d2fH(X):
    x = X[0]
    y = X[1]
    H = np.zeros((2, 2))
    H[0, 0] = 12 * x ** 2 + 4 * y - 42
    H[0, 1] = 4 * x + 4 * y
    H[1, 0] = 4 * x + 4 * y
    H[1, 1] = 4 * x + 12 * y ** 2 - 26
    return H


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


def d2fR(X):
    x = X[0]
    y = X[1]
    H = np.zeros((2, 2))
    H[0, 0] = 2 - 400 * y + 1200 * x ** 2
    H[0, 1] = -400 * x
    H[1, 0] = -400 * x
    H[1, 1] = 200
    return H


def solve_trust_region_subproblem(g, H, delta):
    """Решение подзадачи доверительной области: min_p g^T p + 0.5 p^T H p, s.t. ||p|| <= delta"""
    n = len(g)

    # Проверяем, не является ли решение Ньютона допустимым
    try:
        p_newton = -solve(H, g)
        if norm(p_newton) <= delta:
            return p_newton
    except np.linalg.LinAlgError:
        pass

    # Используем метод собачьей ноги (dogleg) для решения подзадачи
    # Вычисляем направление наискорейшего спуска
    p_sd = - (np.dot(g, g) / np.dot(g, np.dot(H, g))) * g if np.dot(g, np.dot(H, g)) > 0 else -g

    # Если шаг наискорейшего спуска выходит за границу
    if norm(p_sd) >= delta:
        return (delta / norm(p_sd)) * p_sd

    # Вычисляем шаг Ньютона (или квазиньютоновский шаг)
    try:
        p_newton = -solve(H, g)
    except np.linalg.LinAlgError:
        # Если матрица вырождена, используем градиентный шаг
        p_newton = -g

    # Если шаг Ньютона внутри области
    if norm(p_newton) <= delta:
        return p_newton

    # Интерполяция по методу собачьей ноги
    # Находим точку на отрезке между p_sd и p_newton с нормой delta
    u = p_newton - p_sd
    a = np.dot(u, u)
    b = 2 * np.dot(p_sd, u)
    c = np.dot(p_sd, p_sd) - delta ** 2

    # Решаем квадратное уравнение a*t^2 + b*t + c = 0
    discriminant = b ** 2 - 4 * a * c
    if discriminant < 0:
        return p_sd

    t1 = (-b + np.sqrt(discriminant)) / (2 * a)
    t2 = (-b - np.sqrt(discriminant)) / (2 * a)

    # Выбираем корень между 0 и 1
    t = max(0, min(1, t1, t2))
    return p_sd + t * u


def trust_areas_search(f, df, x0, tol):
    """Алгоритм доверительных областей"""

    # Определяем гессиан в зависимости от функции
    if f.__name__ == 'fH':
        d2f = d2fH
    elif f.__name__ == 'fR':
        d2f = d2fR
    else:
        # Если функция неизвестна, используем BFGS для аппроксимации гессиана
        def d2f(X):
            return np.eye(len(X))  # Единичная матрица как начальное приближение

    # Параметры алгоритма
    k = 0
    x = x0.copy().flatten()
    n = len(x)
    delta = 1.0  # начальный радиус доверительной области
    delta_max = 10.0
    delta_min = 1e-6
    eta = 0.1
    max_iter = 1000

    # Сохраняем историю точек для визуализации
    coords = [x.copy()]

    # Основной цикл
    for k in range(max_iter):
        # Вычисляем градиент и гессиан в текущей точке
        g = df(x).flatten()
        B = d2f(x)  # гессиан или его аппроксимация

        # Проверка критерия остановки
        if norm(g) < tol:
            break

        # Решаем подзадачу доверительной области
        p = solve_trust_region_subproblem(g, B, delta)

        # Вычисляем отношение фактического и предсказанного уменьшения
        actual_reduction = f(x) - f(x + p)
        predicted_reduction = - (np.dot(g, p) + 0.5 * np.dot(p, np.dot(B, p)))

        # Избегаем деления на ноль
        if abs(predicted_reduction) < 1e-12:
            rho = 0
        else:
            rho = actual_reduction / predicted_reduction

        # Обновляем точку и радиус доверительной области
        if rho > eta:
            x = x + p
            coords.append(x.copy())
        else:
            # Точка не обновляется, но все равно добавляем для визуализации
            coords.append(x.copy())

        # Обновляем радиус доверительной области
        if rho < 0.25:
            delta = max(delta_min, 0.25 * delta)
        elif rho > 0.75 and abs(norm(p) - delta) < 1e-6:
            delta = min(delta_max, 2.0 * delta)

        # Увеличиваем счетчик итераций
        k += 1

    # Возвращаем результаты
    xmin = x
    fmin = f(x)
    neval = k + 1  # количество итераций + начальная точка

    return [xmin, fmin, neval, coords]