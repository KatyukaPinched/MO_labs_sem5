import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def draw(coords, nsteps, flag, f):
    fig, ax = plt.subplots()
    fig.suptitle('Levenberg-Marquardt method each step visualisation & Contour plot')
    plt.xlim(-4, 4)
    plt.ylim(-4, 4)
    plt.gca().set_aspect('equal', adjustable='box')
    levenberg_marquardt_Draw(ax, coords, nsteps)
    contourPlot(ax, f)
    name = "plot" + flag + ".png"
    fig.savefig(name)
    ad = "<img width=\"900px\" src=\"/resources/" + name + "\">"
    print(ad)


def contourPlot(ax, f):
    x1 = np.arange(-4, 4.1, 0.1)
    m = len(x1)
    y1 = np.arange(-4, 4.1, 0.1)
    n = len(y1)
    [xx, yy] = np.meshgrid(x1, y1)
    F = np.zeros((n, m))

    for i in range(n):
        for j in range(m):
            X = [xx[i, j], yy[i, j]]
            F[i, j] = f(X)

    nlevels = 20
    ax.contour(xx, yy, F, nlevels, linewidths=1)
    ax.set_xlabel('x')
    ax.set_ylabel('y')


def levenberg_marquardt_Draw(ax, coords, nsteps):
    fSize = 11
    x0 = coords[0]
    x0 = np.array(x0).flatten()
    ax.text(x0[0] + 0.03, x0[1] + 0.1, str(0), fontsize=fSize)

    for i in range(nsteps - 1):
        x0 = np.array(coords[i]).flatten()
        x1 = np.array(coords[i + 1]).flatten()
        ax.plot([x0[0], x1[0]], [x0[1], x1[1]], lw=1.2, marker='s', ms=0.2)

    x1 = np.array(coords[-1]).flatten()
    ax.text(x1[0] - 0.2, x1[1] - 0.25, str(nsteps), fontsize=fSize)
    ax.scatter(x1[0], x1[1], marker='o', c='red', zorder=12)