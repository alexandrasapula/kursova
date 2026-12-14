import json, os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from solow_model import *

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 11, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 150, "savefig.bbox": "tight",
                     "mathtext.fontset": "stix", "axes.spines.top": False, "axes.spines.right": False})
C = ["#1f3a5f", "#c0392b", "#2e8b57", "#e08e0b", "#6c3483", "#555555"]
os.makedirs("fig", exist_ok=True)
base = Params()
R = {}
ss = steady_state(base)
R["base"] = dict(alpha=base.alpha, s=base.s, delta=base.delta, n=base.n, g=base.g, d=base.d, **{k+"_star": v for k, v in ss.items()},
                 lam=convergence_rate(base), half=np.log(2)/convergence_rate(base),
                 t95=-np.log(0.05)/convergence_rate(base))
gold = golden_rule(base); R["gold"] = gold
def save(name): plt.savefig(f"fig/{name}.png"); plt.close()

# ---------- Рис.1 фазова діаграма ----------
k = np.linspace(0, 14, 400)
fig, ax = plt.subplots(figsize=(6.2, 4))
ax.plot(k, base.s*f(k, base), C[0], label=r"$s\,k^{\alpha}$ (заощадження)")
ax.plot(k, base.d*k, C[1], label=r"$(\delta+n+g)\,k$ (ефективна амортизація)")
ax.plot(ss["k"], base.s*ss["y"], "ko"); ax.axvline(ss["k"], ls="--", c="gray", lw=0.8)
ax.annotate(r"$k^{*}=%.2f$" % ss["k"], (ss["k"], 0.05), (ss["k"]+0.5, 0.12), fontsize=11)
ax.set_xlabel(r"$k$ — капітал на одиницю ефективної праці"); ax.set_ylabel("інвестиції на одиницю ефективної праці")
ax.set_xlim(0, 14); ax.set_ylim(0, 1.1); ax.legend(frameon=False, loc="upper left")
save("f1_phase")

# ---------- Рис.2 перехідні траєкторії ----------
T = 120
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4))
traj = {}
for k0, col, lab in [(0.5, C[0], r"$k_0=0{,}5$"), (ss["k"]*2.5, C[1], r"$k_0=2{,}5\,k^{*}$")]:
    t, kk = integrate(k0, base, T, 0.05)
    traj[lab] = (t, kk)
    axs[0].plot(t, kk, col, label=lab); axs[1].plot(t, f(kk, base), col, label=lab); axs[2].plot(t, (1-base.s)*f(kk, base), col, label=lab)
for ax, v, ttl in zip(axs, [ss["k"], ss["y"], ss["c"]], ["$k(t)$", "$y(t)$", "$c(t)$"]):
    ax.axhline(v, ls="--", c="gray", lw=0.8); ax.set_title(ttl); ax.set_xlabel("$t$, роки")
axs[0].legend(frameon=False, fontsize=9)
fig.tight_layout(); save("f2_transition")
t, kk = integrate(0.5, base, T, 0.05)
R["transition"] = dict(k0=0.5, t_k_at=[], k_at={str(x): float(np.interp(x, t, kk)) for x in [0, 10, 25, 50, 100, 120]},
                       y_at={str(x): float(np.interp(x, t, f(kk, base))) for x in [0, 10, 25, 50, 100, 120]},
                       c_at={str(x): float((1-base.s)*np.interp(x, t, f(kk, base))) for x in [0, 10, 25, 50, 100, 120]})
t2, kk2 = integrate(ss["k"]*2.5, base, T, 0.05)
R["transition_hi"] = dict(k0=float(ss["k"]*2.5), k_at={str(x): float(np.interp(x, t2, kk2)) for x in [0, 10, 25, 50, 100]})
# growth rate of k along path
gk = rhs(kk, base)/kk
R["transition"]["growth_k_0"] = float(gk[0])

# ---------- Дискретна модель vs неперервна ----------
td, kd = integrate_discrete(0.5, base, 120)
R["discrete"] = dict(k_end=float(kd[-1]), k_cont_end=float(np.interp(120, t, kk)), max_diff=float(np.max(np.abs(kd - np.interp(td, t, kk)))))

# ---------- Верифікація ----------
ver = {}
tt = np.linspace(0, 100, 1001)
rows = []
for h in [2.0, 1.0, 0.5, 0.25, 0.1, 0.05]:
    out = {"h": h}
    for m in ["euler", "rk4"]:
        te, ke = integrate(0.5, base, 100, h, m)
        ex = exact_solution(te, 0.5, base)
        out[m] = float(np.max(np.abs(ke-ex)))
    rows.append(out)
ver["errors"] = rows
# порядки точності
for m in ["euler", "rk4"]:
    e = [r[m] for r in rows]; hs = [r["h"] for r in rows]
    ver["order_"+m] = float(np.polyfit(np.log(hs[:4]), np.log(e[:4]), 1)[0])
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6))
te, ke = integrate(0.5, base, 100, 1.0, "rk4"); te2, ke2 = integrate(0.5, base, 100, 1.0, "euler")
axs[0].plot(tt, exact_solution(tt, 0.5, base), C[0], label="аналітичний розв'язок")
axs[0].plot(te2[::4], ke2[::4], "s", c=C[1], ms=4, label="Ейлер, $h=1$")
axs[0].plot(te[::4], ke[::4], "o", c=C[2], ms=4, mfc="none", label="РК4, $h=1$")
axs[0].set_xlabel("$t$, роки"); axs[0].set_ylabel("$k(t)$"); axs[0].legend(frameon=False)
hs = [r["h"] for r in rows]
axs[1].loglog(hs, [r["euler"] for r in rows], "s-", c=C[1], label="Ейлер (порядок ≈ %.2f)" % ver["order_euler"])
axs[1].loglog(hs, [r["rk4"] for r in rows], "o-", c=C[2], label="РК4 (порядок ≈ %.2f)" % ver["order_rk4"])
axs[1].set_xlabel("крок $h$"); axs[1].set_ylabel(r"$\max_t|k_{num}-k_{exact}|$"); axs[1].legend(frameon=False)
fig.tight_layout(); save("f3_verif")
# граничні випадки
b = {}
p0 = base.copy(s=0.0); t0, k0_ = integrate(1.0, p0, 200, 0.05)
b["s0_k_end"] = float(k0_[-1]); b["s0_exact_end"] = float(exact_solution(200.0, 1.0, p0))
p1 = base.copy(alpha=0.0); b["a0_k_star"] = steady_state(p1)["k"]; b["a0_formula"] = base.s/base.d; b["a0_y"] = steady_state(p1)["y"]
p2 = base.copy(alpha=0.99, s=0.25, delta=0.05, n=0.01, g=0.02); b["a099_lam"] = convergence_rate(p2)
p3 = base.copy(delta=0.0, n=0.0, g=0.0)
b["d0_rhs_k1"] = float(rhs(1.0, p3))
# рівновага: правої частини
b["rhs_at_kstar"] = float(rhs(ss["k"], base))
# баланс. зростання
pt = base.copy()
tg = np.linspace(0, 200, 4001); kg = exact_solution(tg, 0.5, pt); A = np.exp(pt.g*tg); L = np.exp(pt.n*tg)
Y = A*L*f(kg, pt); ypw = Y/L
gy = np.gradient(np.log(ypw), tg); gY = np.gradient(np.log(Y), tg)
b["g_ypw_end"] = float(gy[-1]); b["g_Y_end"] = float(gY[-1]); b["g_ypw_0"] = float(gy[0])
ver["bound"] = b
# золоте правило чисельно
sg = np.linspace(0.001, 0.999, 9999); cs = np.array([steady_state(base.copy(s=x))["c"] for x in sg])
ver["gold_num_s"] = float(sg[np.argmax(cs)]); ver["gold_num_c"] = float(cs.max())
R["ver"] = ver

# ---------- Дослідження: норма заощадження ----------
srows = []
for s in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
    q = base.copy(s=s); e = steady_state(q); srows.append(dict(s=s, **e, lam=convergence_rate(q)))
R["s_table"] = srows
sg2 = np.linspace(0.01, 0.99, 300)
E = [steady_state(base.copy(s=x)) for x in sg2]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3))
for ax, key, ttl in zip(axs, ["k", "y", "c"], ["$k^{*}(s)$", "$y^{*}(s)$", "$c^{*}(s)$"]):
    ax.plot(sg2, [e[key] for e in E], C[0]); ax.set_title(ttl); ax.set_xlabel("$s$")
axs[2].axvline(base.alpha, ls="--", c=C[1], lw=0.9); axs[2].annotate(r"$s=\alpha$", (base.alpha, 0.1), (base.alpha+0.05, 0.1), color=C[1])
fig.tight_layout(); save("f4_s_static")
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.5))
for s, col in zip([0.15, 0.25, 0.35, 0.45], C):
    q = base.copy(s=s); tt_, kk_ = integrate(1.0, q, 120, 0.05)
    axs[0].plot(tt_, f(kk_, q), col, label=f"$s={s:.2f}$"); axs[1].plot(tt_, (1-s)*f(kk_, q), col, label=f"$s={s:.2f}$")
axs[0].set_title("$y(t)$"); axs[1].set_title("$c(t)$")
for a in axs: a.set_xlabel("$t$, роки")
axs[0].legend(frameon=False, fontsize=9); fig.tight_layout(); save("f5_s_dyn")
# Еластичність y* за s
R["s_elast"] = float(base.alpha/(1-base.alpha))
# перехід: підвищення s з 0.25 до 0.35 у t=0
q1 = base.copy(s=0.35); e1 = steady_state(q1)
R["s_jump"] = dict(y_ratio=e1["y"]/ss["y"], k_ratio=e1["k"]/ss["k"])
# стрибок s: траєкторія споживання
tt_, kk_ = integrate(ss["k"], q1, 150, 0.05)
c_path = (1-0.35)*f(kk_, q1)
R["s_jump"]["c0"] = float(c_path[0]); R["s_jump"]["c_min"] = float(c_path.min()); R["s_jump"]["c_end"] = float(c_path[-1])
R["s_jump"]["c_old"] = ss["c"]
R["s_jump"]["t_cross"] = float(tt_[np.argmax(c_path >= ss["c"])]) if (c_path >= ss["c"]).any() else None
R["s_jump"]["t_cross"] = float(tt_[np.where(c_path >= ss["c"])[0][np.where(c_path >= ss["c"])[0] > 0][0]]) if len(np.where(c_path >= ss["c"])[0][np.where(c_path>=ss["c"])[0]>0]) else None
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.plot(tt_, c_path, C[0]); ax.axhline(ss["c"], ls="--", c="gray", lw=0.8); ax.axhline(e1["c"], ls=":", c=C[1], lw=1)
ax.set_xlabel("$t$, роки"); ax.set_ylabel("$c(t)$"); fig.tight_layout(); save("f6_s_jump")

# ---------- амортизація та приріст населення ----------
drows = []
for dl in [0.02, 0.03, 0.05, 0.07, 0.10]:
    q = base.copy(delta=dl); e = steady_state(q); drows.append(dict(delta=dl, **e, lam=convergence_rate(q)))
nrows = []
for nn in [-0.01, 0.0, 0.01, 0.02, 0.03]:
    q = base.copy(n=nn); e = steady_state(q); nrows.append(dict(n=nn, **e, lam=convergence_rate(q)))
R["d_table"] = drows; R["n_table"] = nrows
dg = np.linspace(0.03, 0.12, 100)
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.5))
for dl, col in zip([0.02, 0.05, 0.08], C):
    q = base.copy(delta=dl); tt_, kk_ = integrate(1.0, q, 150, 0.05); axs[0].plot(tt_, f(kk_, q), col, label=rf"$\delta={dl:.2f}$")
for nn, col in zip([0.0, 0.01, 0.03], C):
    q = base.copy(n=nn); tt_, kk_ = integrate(1.0, q, 150, 0.05); axs[1].plot(tt_, f(kk_, q), col, label=rf"$n={nn:.2f}$")
axs[0].set_title("$y(t)$ при різних $\\delta$"); axs[1].set_title("$y(t)$ при різних $n$")
for a in axs: a.set_xlabel("$t$, роки"); a.legend(frameon=False, fontsize=9)
fig.tight_layout(); save("f7_delta_n")
# теплова карта y*(s, n)
S = np.linspace(0.05, 0.5, 80); N = np.linspace(-0.01, 0.04, 80)
Z = np.array([[steady_state(base.copy(s=s_, n=n_))["y"] for s_ in S] for n_ in N])
fig, ax = plt.subplots(figsize=(6.2, 4.2)); im = ax.imshow(Z, origin="lower", aspect="auto", extent=[S[0], S[-1], N[0], N[-1]], cmap="viridis")
cs_ = ax.contour(S, N, Z, colors="white", linewidths=0.6); ax.clabel(cs_, fmt="%.1f", fontsize=8)
ax.grid(False); ax.set_xlabel("$s$"); ax.set_ylabel("$n$"); plt.colorbar(im, label="$y^{*}$"); save("f8_heat")
# обернена задача: нейтральна комбінація
R["n_shift"] = dict(n_double=steady_state(base.copy(n=0.03))["y"]/ss["y"])

# ---------- технологічний прогрес ----------
grows = []
for g in [0.0, 0.01, 0.02, 0.03]:
    q = base.copy(g=g); e = steady_state(q)
    A100 = np.exp(g*100); A50 = np.exp(g*50)
    grows.append(dict(g=g, **e, lam=convergence_rate(q), A50=A50, A100=A100, ypw100=A100*e["y"], growth_Y=g+base.n))
R["g_table"] = grows
tg = np.linspace(0, 100, 1001)
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6))
for g, col in zip([0.0, 0.01, 0.02, 0.03], C):
    q = base.copy(g=g); kg = exact_solution(tg, 1.0, q); yw = np.exp(g*tg)*f(kg, q)
    axs[0].plot(tg, yw, col, label=f"$g={g:.2f}$"); axs[1].plot(tg, np.log(yw), col, label=f"$g={g:.2f}$")
axs[0].set_title("$Y/L=A(t)\\,y(t)$"); axs[1].set_title("$\\ln(Y/L)$")
for a in axs: a.set_xlabel("$t$, роки")
axs[0].legend(frameon=False, fontsize=9); fig.tight_layout(); save("f9_tech")
# зміна g в момент t=50 (з 0.01 до 0.03) — траєкторія
T1, T2 = 50, 100
qa = base.copy(g=0.01); k_a = exact_solution(np.linspace(0, T1, 501), 0.5, qa); kT = k_a[-1]
qb = base.copy(g=0.03); k_b = exact_solution(np.linspace(0, T2-T1, 501), kT, qb)
ta = np.linspace(0, T1, 501); tb = np.linspace(T1, T2, 501)
yw_a = np.exp(0.01*ta)*f(k_a, qa); yw_b = np.exp(0.01*T1+0.03*(tb-T1))*f(k_b, qb)
# рівномірний ріст у 1% напротязі
yw_ref = np.exp(0.01*np.concatenate([ta, tb]))*f(exact_solution(np.concatenate([ta, tb]), 0.5, qa), qa)
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.5))
axs[0].plot(ta, np.log(yw_a), C[0]); axs[0].plot(tb, np.log(yw_b), C[1], label=r"$g$: 0,01 → 0,03 при $t=50$")
axs[0].plot(np.concatenate([ta, tb]), np.log(yw_ref), "k--", lw=0.9, label=r"$g=0{,}01$ без змін")
axs[0].set_xlabel("$t$, роки"); axs[0].set_ylabel("$\\ln(Y/L)$"); axs[0].legend(frameon=False, fontsize=9)
# одноразовий стрибок A (рівень) у t=50: ефективний k падає
A_jump = 1.5; k_after = kT/A_jump
tc = np.linspace(0, 50, 501); k_c = exact_solution(tc, k_after, qa)
yw_c = A_jump*np.exp(0.01*(50+tc))*f(k_c, qa)
axs[1].plot(ta, np.log(yw_a), C[0], label="до шоку"); axs[1].plot(50+tc, np.log(yw_c), C[2], label=r"одноразове $A\times1{,}5$ при $t=50$")
axs[1].plot(np.concatenate([ta, 50+tc]), np.log(np.exp(0.01*np.concatenate([ta, 50+tc]))*f(exact_solution(np.concatenate([ta, 50+tc]), 0.5, qa), qa)), "k--", lw=0.9, label="без шоку")
axs[1].set_xlabel("$t$, роки"); axs[1].legend(frameon=False, fontsize=9)
fig.tight_layout(); save("f10_tech_shock")
R["g_change"] = dict(yw_T=float(yw_b[-1]), yw_ref_T=float(yw_ref[-1]), ratio=float(yw_b[-1]/yw_ref[-1]),
                     growth_after_end=float(np.gradient(np.log(yw_b), tb)[-1]), growth_before_end=float(np.gradient(np.log(yw_a), ta)[-1]))
R["A_jump"] = dict(factor=A_jump, yw_before=float(np.exp(0.01*50)*f(kT, qa)), yw_after0=float(yw_c[0]), yw_end=float(yw_c[-1]), yw_ref_end=float(np.exp(0.01*100)*f(exact_solution(100.0, 0.5, qa), qa)))
R["A_jump"]["k_ratio"] = float(k_after/kT)

# ---------- золоте правило ----------
agrid = [0.25, 0.33, 0.40]
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6))
sg3 = np.linspace(0.001, 0.999, 500)
grt = []
for a, col in zip(agrid, C):
    q = base.copy(alpha=a); cc = [steady_state(q.copy(s=x))["c"] for x in sg3]
    axs[0].plot(sg3, cc, col, label=rf"$\alpha={a:.2f}$"); axs[0].plot(a, steady_state(q.copy(s=a))["c"], "o", c=col)
    gg = golden_rule(q); grt.append(dict(alpha=a, s=a, k=gg["k"], y=gg["y"], c=gg["c"], mpk=a*gg["k"]**(a-1), d=q.d))
axs[0].set_xlabel("$s$"); axs[0].set_ylabel("$c^{*}(s)$"); axs[0].legend(frameon=False)
R["gold_table"] = grt
# золоте правило для різних δ+n+g
gt2 = []
for dl in [0.03, 0.05, 0.08]:
    q = base.copy(delta=dl); gg = golden_rule(q); gt2.append(dict(delta=dl, d=q.d, k=gg["k"], y=gg["y"], c=gg["c"]))
R["gold_table_d"] = gt2
# динамічна неефективність: s=0.5 -> s=alpha
q_hi = base.copy(s=0.55); e_hi = steady_state(q_hi); q_g = base.copy(s=base.alpha)
tt_, kk_ = integrate(e_hi["k"], q_g, 120, 0.05); c_trans = (1-base.alpha)*f(kk_, q_g)
tt2_, kk2_ = integrate(steady_state(base.copy(s=0.25))["k"], q_g, 120, 0.05); c_trans2 = (1-base.alpha)*f(kk2_, q_g)
axs[1].plot(tt_, c_trans, C[0], label=r"з $s=0{,}55$ до $s=\alpha$"); axs[1].plot(tt2_, c_trans2, C[2], label=r"з $s=0{,}25$ до $s=\alpha$")
axs[1].axhline(steady_state(q_g)["c"], ls="--", c="gray", lw=.8); axs[1].axhline(e_hi["c"], ls=":", c=C[0], lw=.8)
axs[1].set_xlabel("$t$, роки"); axs[1].set_ylabel("$c(t)$"); axs[1].legend(frameon=False, fontsize=9)
fig.tight_layout(); save("f11_gold")
R["gold_dyn"] = dict(s_hi=0.55, c_hi=e_hi["c"], c_gold=steady_state(q_g)["c"], c0_after=float(c_trans[0]), k_hi=e_hi["k"],
                     c_lo=steady_state(base.copy(s=0.25))["c"], c_lo_start=float(c_trans2[0]), c_lo_min=float(c_trans2.min()))
# ефективна точка першого перевищення у випадку s: 0.25 -> alpha
idx = np.where(c_trans2 >= steady_state(base.copy(s=0.25))["c"])[0]
idx = idx[idx > 0]
R["gold_dyn"]["t_recover"] = float(tt2_[idx[0]]) if len(idx) else None

# ---------- швидкість зближення: сценарії ----------
sc = {
 "Базовий": base,
 "Високі заощадження (s=0,40)": base.copy(s=0.40),
 "Висока амортизація (δ=0,10)": base.copy(delta=0.10),
 "Швидке зростання населення (n=0,03)": base.copy(n=0.03),
 "Швидкий техн. прогрес (g=0,04)": base.copy(g=0.04),
 "Висока частка капіталу (α=0,50)": base.copy(alpha=0.5),
}
srow = []
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for (name, q), col in zip(sc.items(), C):
    e = steady_state(q); lam = convergence_rate(q)
    k0 = 0.2*e["k"]
    tt_, kk_ = integrate(k0, q, 150, 0.05)
    gap = np.abs(f(kk_, q)-e["y"])/np.abs(f(k0, q)-e["y"])
    axs[0].plot(tt_, f(kk_, q)/e["y"], col, label=name); axs[1].semilogy(tt_, gap, col, label=name)
    # час до 50% та 95% розриву за y (числово)
    t50 = tt_[np.argmax(gap <= 0.5)]; t95 = tt_[np.argmax(gap <= 0.05)]
    srow.append(dict(name=name, alpha=q.alpha, s=q.s, delta=q.delta, n=q.n, g=q.g, d=q.d, k_star=e["k"], y_star=e["y"], lam=lam, half=np.log(2)/lam,
                     t95=-np.log(0.05)/lam, t50_num=float(t50), t95_num=float(t95)))
axs[0].set_title("$y(t)/y^{*}$, $k_0=0{,}2\\,k^{*}$"); axs[1].set_title("відносний розрив $|y-y^{*}|/|y_0-y^{*}|$")
for a in axs: a.set_xlabel("$t$, роки")
axs[0].legend(frameon=False, fontsize=7.5, loc="lower right"); axs[1].set_ylim(1e-3, 1.2)
fig.tight_layout(); save("f12_conv")
R["scen"] = srow
# нелінійність: залежність часу від початкової відстані
R["lam_table"] = [dict(alpha=a, lam=convergence_rate(base.copy(alpha=a)), half=np.log(2)/convergence_rate(base.copy(alpha=a))) for a in [0.2, 0.33, 0.5, 0.7]]

# ---------- Лінеаризація vs точна ----------
zs = ss["k"]**(1-base.alpha)
lam = convergence_rate(base)
# похідна rhs у k*
dk = 1e-6; slope = (rhs(ss["k"]+dk, base)-rhs(ss["k"]-dk, base))/(2*dk)
R["linear"] = dict(slope=float(slope), minus_lam=-lam)
# Рис. A: фазова траєкторія в (k, dk/dt)
with open("results.json", "w", encoding="utf-8") as fh:
    json.dump(R, fh, ensure_ascii=False, indent=1)
print("Готово: рисунки збережено в папці fig, числа – у results.json")