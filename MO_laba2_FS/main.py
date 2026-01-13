from fibonaccisearch import fsearch
from drawplot import gs2slides

print("Find:")
interval = [-2, 10]
tol = 1e-10
[xmin, fmin, neval, coords] = fsearch(interval,tol)
print([xmin, fmin, neval])

gs2slides(interval,coords)