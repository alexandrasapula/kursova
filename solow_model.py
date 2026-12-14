import numpy as np


class Params:
    """Параметри моделі: alpha, s, delta, n, g."""
    def __init__(self, alpha=0.33, s=0.25, delta=0.05, n=0.01, g=0.02):
        self.alpha, self.s, self.delta, self.n, self.g = alpha, s, delta, n, g

    @property
    def d(self):
        return self.delta + self.n + self.g

    def copy(self, **kw):
        p = Params(self.alpha, self.s, self.delta, self.n, self.g)
        for k, v in kw.items():
            setattr(p, k, v)
        return p


def f(k, p):
    return np.power(k, p.alpha)


def rhs(k, p):
    return p.s * f(k, p) - p.d * k


def steady_state(p):
    """Аналітичні рівноважні значення k*, y*, c*, i*."""
    k = (p.s / p.d) ** (1.0 / (1.0 - p.alpha))
    y = k ** p.alpha
    return dict(k=k, y=y, c=(1 - p.s) * y, i=p.s * y)


def convergence_rate(p):
    return (1.0 - p.alpha) * p.d


def exact_solution(t, k0, p):
    """Точний розв'язок (рівняння Бернуллі): z = k^(1-alpha) релаксує до z*."""
    z_star = p.s / p.d
    z0 = k0 ** (1.0 - p.alpha)
    z = z_star + (z0 - z_star) * np.exp(-convergence_rate(p) * t)
    return z ** (1.0 / (1.0 - p.alpha))


def integrate(k0, p, T, h, method="rk4"):
    """Чисельне інтегрування ОДР методом Ейлера або Рунге–Кутти 4-го порядку."""
    n_steps = int(round(T / h))
    t = np.linspace(0.0, n_steps * h, n_steps + 1)
    k = np.empty(n_steps + 1)
    k[0] = k0
    for i in range(n_steps):
        x = k[i]
        if method == "euler":
            k[i + 1] = x + h * rhs(x, p)
        else:
            k1 = rhs(x, p)
            k2 = rhs(x + 0.5 * h * k1, p)
            k3 = rhs(x + 0.5 * h * k2, p)
            k4 = rhs(x + h * k3, p)
            k[i + 1] = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return t, k


def integrate_discrete(k0, p, T):
    """Дискретна версія: k_{t+1} = [s k^a + (1-delta) k] / [(1+n)(1+g)]."""
    k = np.empty(T + 1)
    k[0] = k0
    for t in range(T):
        inv = p.s * k[t] ** p.alpha
        k[t + 1] = (inv + (1 - p.delta) * k[t]) / ((1 + p.n) * (1 + p.g))
    return np.arange(T + 1), k


def golden_rule(p):
    """Золоте правило: s_gold = alpha; c_gold = k_gold^a - (delta+n+g) k_gold."""
    q = p.copy(s=p.alpha)
    ss = steady_state(q)
    return dict(s=p.alpha, **ss)
