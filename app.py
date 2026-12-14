import numpy as np
from matplotlib.figure import Figure
from solow_model import Params, steady_state, convergence_rate, integrate, f, golden_rule


# (ключ, підпис, мінімум, максимум, початкове значення, крок)
SLIDERS = [
    ("alpha", "α – частка капіталу", 0.05, 0.90, 0.33, 0.01),
    ("s", "s – норма заощадження", 0.01, 0.95, 0.25, 0.01),
    ("delta", "δ – амортизація", 0.00, 0.20, 0.05, 0.005),
    ("n", "n – приріст населення", -0.02, 0.05, 0.01, 0.0025),
    ("g", "g – технологічний прогрес", 0.00, 0.06, 0.02, 0.0025),
    ("k0", "k₀ – початковий капітал", 0.10, 20.0, 1.00, 0.1),
    ("T", "T – горизонт, років", 20, 300, 120, 5),
]
DEFAULTS = {k: v for k, _, _, _, v, _ in SLIDERS}


def compute(v):
    """Розрахунок за словником значень v; повертає дані для графіків (без GUI)."""
    p = Params(v["alpha"], v["s"], v["delta"], v["n"], v["g"])
    ss = steady_state(p) if p.d > 1e-9 else None
    t, k = integrate(v["k0"], p, v["T"], 0.05, "rk4")
    gold = golden_rule(p) if p.d > 1e-9 else None
    return dict(p=p, ss=ss, t=t, k=k, y=f(k, p), c=(1 - p.s) * f(k, p),
                lam=convergence_rate(p) if ss else None, gold=gold if ss else None)


def draw(fig, d, limits=None):
    """Малює чотири панелі"""
    fig.clear()
    p, ss, t = d["p"], d["ss"], d["t"]
    ax = fig.subplots(2, 2)
    star = lambda key: ss[key] if ss else None
    series = [(ax[0, 0], d["k"], star("k"), "k(t) – капітал на од. ефективної праці"),
              (ax[0, 1], d["y"], star("y"), "y(t) – випуск на од. ефективної праці"),
              (ax[1, 0], d["c"], star("c"), "c(t) – споживання на од. ефективної праці")]
    for a, ser, level, title in series:
        a.plot(t, ser, color="#1f3a5f")
        if level is not None:
            a.axhline(level, ls="--", color="gray", lw=0.9)
        a.set_title(title, fontsize=9)
        a.set_xlabel("t, роки", fontsize=8)
        a.grid(alpha=0.3)
    kmax = 1.1 * float(np.max(d["k"]))
    if ss:
        kmax = max(kmax, 1.2 * ss["k"])
    kk = np.linspace(0, kmax, 300)
    a = ax[1, 1]
    a.plot(kk, p.s * f(kk, p), color="#1f3a5f", label="s·k^α")
    a.plot(kk, p.d * kk, color="#c0392b", label="(δ+n+g)·k")
    if ss:
        a.plot(ss["k"], p.s * ss["y"], "ko")
    a.set_title("Фазова діаграма", fontsize=9)
    a.set_xlabel("k", fontsize=8)
    a.legend(fontsize=8, frameon=False)
    a.grid(alpha=0.3)
    if limits:
        for axis, (xl, yl) in zip(ax.flat, limits):
            axis.set_xlim(xl)
            axis.set_ylim(yl)
    fig.tight_layout()
    return [(axis.get_xlim(), axis.get_ylim()) for axis in ax.flat]


def info_text(d):
    ss, g = d["ss"], d["gold"]
    if ss is None:
        return ("Стаціонарного стану немає:\nδ + n + g ≤ 0, капітал на одиницю\n"
                "ефективної праці зростає необмежено.")
    return (f"Рівновага:  k* = {ss['k']:.4g},  y* = {ss['y']:.4g},\n"
            f"c* = {ss['c']:.4g},  i* = {ss['i']:.4g}\n\n"
            f"Швидкість збіжності λ = {d['lam']:.4f} 1/рік\n"
            f"Півперіод розриву = {np.log(2) / d['lam']:.1f} років\n\n"
            f"Золоте правило: s = α = {g['s']:.2f}\n"
            f"c_gold = {g['c']:.3f}  (поточне c* = {ss['c']:.3f})")


def main():
    import tkinter as tk
    from tkinter import ttk, filedialog
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    root = tk.Tk()
    root.title("Модель Солоу")
    root.geometry("1180x720")

    left = ttk.Frame(root, padding=8)
    left.pack(side="left", fill="y")
    right = ttk.Frame(root)
    right.pack(side="right", fill="both", expand=True)

    fig = Figure(figsize=(8, 6), dpi=100)
    canvas = FigureCanvasTkAgg(fig, master=right)
    canvas.get_tk_widget().pack(fill="both", expand=True)

    vars_, labels = {}, {}
    fixed = {"lim": None}
    scale_var = tk.BooleanVar(value=False)

    def values():
        return {k: vars_[k].get() for k in vars_}

    def update(*_):
        v = values()
        for key, _, _, _, _, step in SLIDERS:
            val = round(v[key] / step) * step
            v[key] = val
            labels[key].config(text=f"{val:g}")
        d = compute(v)
        fixed_now = fixed["lim"] if scale_var.get() else None
        fixed["cur"] = draw(fig, d, fixed_now)
        canvas.draw_idle()
        info.config(text=info_text(d))

    for key, text, lo, hi, init, step in SLIDERS:
        ttk.Label(left, text=text).pack(anchor="w", pady=(6, 0))
        row = ttk.Frame(left)
        row.pack(fill="x")
        var = tk.DoubleVar(value=init)
        vars_[key] = var
        ttk.Scale(row, from_=lo, to=hi, variable=var, length=220, command=update).pack(side="left")
        labels[key] = ttk.Label(row, text=f"{init:g}", width=7)
        labels[key].pack(side="left", padx=6)

    def reset():
        for k, val in DEFAULTS.items():
            vars_[k].set(val)
        scale_var.set(False)
        fixed["lim"] = None
        update()

    def toggle_scale():
        fixed["lim"] = fixed.get("cur") if scale_var.get() else None
        update()

    def set_gold():
        vars_["s"].set(vars_["alpha"].get())
        update()

    def save():
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            fig.savefig(path, dpi=200, bbox_inches="tight")

    btns = ttk.Frame(left)
    btns.pack(fill="x", pady=10)
    ttk.Button(btns, text="Скинути", command=reset).pack(side="left", padx=2)
    ttk.Button(btns, text="s = α (золоте правило)", command=set_gold).pack(side="left", padx=2)
    ttk.Checkbutton(left, text="Фіксувати шкалу осей", variable=scale_var,
                    command=toggle_scale).pack(anchor="w", pady=(4, 2))
    ttk.Button(left, text="Зберегти графіки у PNG", command=save).pack(fill="x", pady=2)

    info = ttk.Label(left, justify="left", font=("Courier New", 10), wraplength=290)
    info.pack(anchor="w", pady=14)

    update()
    root.mainloop()


if __name__ == "__main__":
    main()