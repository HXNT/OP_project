import nbformat as nbf
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Максимин как нейросеть с вниманием

Задача: $\displaystyle \Phi(x)=\max_{1\le m\le M}F_m(x)\to\min_{x\in[a,b]^n}$, $F_m$ — гладкие.

Структура блокнота:

0. Постановка, тестовая задача с эталоном и одна важная поправка к ней.
1. **Этап 1.** Softmax-вентиль как слой `nn.Module`, расписание $\gamma_k\to\ln M/\varepsilon$, мягкий и жёсткий выбор у ребра.
2. **Этап 2.** Диагностика неудачи: осцилляции, спектр $\mathrm{FFT}(\nabla\Phi_\gamma)$, механизм, почему уменьшение шага не помогает.
3. **Этап 3.** Адаптивное ядро $d=C(w(g))\,g$ через БПФ: дифференцируемость, доказательство $\langle d,g\rangle>0$, $O(n\log n)$, интерпретация как самовнимание.
4. **Этап 4.** Обучаемый оптимизатор: развёртка на $K$ шагов, Adam, эффект короткого горизонта и борьба с ним, проверка на свежих стартах.
5. Бонус: перенос на другие $(n,M)$, логит-параметризация вместо проекции, многоголовый фильтр с разными температурами.
6. Ограничения и ответы на вопросы этапов (кратко).

Дополнительно к основным этапам: проверка формулы градиента и оценки log-sum-exp, точная формула кривизны в оптимуме против численного гессиана, честное сравнение с подбором шага для каждого метода и ablation ядра, устойчивость этапа 4 к сидам, обучение параметров ядра вместе с расписаниями.

Весь блокнот воспроизводим: все генераторы случайных чисел зафиксированы, вычисления в `float64` на CPU, полный прогон занимает около 9 минут на CPU.
""")

md(r"""
## 0. Постановка

**Гладкая замена максимума** (log-sum-exp с обратной температурой $\gamma>0$):
$$
\Phi_\gamma(x)=\frac1\gamma\ln\sum_{m=1}^M e^{\gamma F_m(x)},\qquad
\max_m F_m\le\Phi_\gamma\le\max_m F_m+\frac{\ln M}{\gamma},\qquad
\nabla\Phi_\gamma=\sum_m p_m\nabla F_m,\quad p=\operatorname{softmax}(\gamma F).
$$
Поэтому для точности $\varepsilon$ достаточно $\gamma\ge\ln M/\varepsilon$. Гессиан:
$$
\nabla^2\Phi_\gamma=\sum_m p_m\nabla^2F_m+\gamma\,\mathrm{Cov}_p(\nabla F),
$$
второе слагаемое растёт **линейно по $\gamma$**. Это ключ к этапу 2.

**Тестовая задача.** $F_m(x)=f_0(y)+\langle a_m,y\rangle$, где $y=x-x^*$, $f_0(y)=\frac\mu2\|y\|^2+\frac\kappa2\|Dy\|^2$, $(Dy)_i=y_{i+1}-y_i$ (циклически), $x^*$ — гладкий периодический профиль, $a_m$ — знакопеременный зигзаг $(-1)^i$ с гладкой огибающей и небольшим шумом.

**Почему эталон точен.** Пусть $\lambda\in\Delta_M$ (симплекс) и $\sum_m\lambda_m a_m=0$. Тогда
$\Phi(x)\ge\sum_m\lambda_mF_m(x)=f_0(y)+\langle\sum_m\lambda_m a_m,y\rangle=f_0(y)\ge0=\Phi(x^*)$,
причём $f_0$ сильно выпукла ($\mu>0$), значит $x^*$ — единственный минимум и $F_m(x^*)=0$ для всех $m$: активны все $M$ ветвей.

**Поправка к условию (важно).** В задании стоит $\sum_m a_m=0$, то есть $\lambda_m=1/M$. Но тогда в $x^*$ все $F_m$ равны, $p=\operatorname{softmax}(\gamma F)$ **ровно равномерно** и
$\nabla\Phi_\gamma(x^*)=\frac1M\sum_m a_m=0$ при **любом** $\gamma$. То есть $x^*=\arg\min\Phi_\gamma$ для всех $\gamma$, сглаживание вообще не смещает решение, и выгоднее всего брать маленькое $\gamma$, а расписание $\gamma_k\to\ln M/\varepsilon$ становится бессмысленным (проверено ниже численно). Чтобы задача проверяла то, что задумано, основная тестовая задача использует **неравномерные** веса $\lambda$: $\sum_m\lambda_m a_m=0$. Эталон остаётся тем же ($\Phi(x^*)=0$, все ветви активны), но у $\Phi_\gamma$ появляется смещение порядка $1/\gamma$. Вариант из условия ($\lambda_m=1/M$) доступен флагом `uniform=True`.
""")

code(r"""
import math, time
import numpy as np
import torch
import matplotlib.pyplot as plt
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)          # детерминизм и стабильное время
torch.manual_seed(0)
plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': .3})

class Problem:
    # Тестовая максиминная задача с известным оптимумом x*, Phi(x*) = 0.
    def __init__(self, n=48, M=8, mu=0.05, kappa=1.0, amp=0.3, noise=0.1,
                 lo=-2., hi=2., seed=0, uniform=False):
        g = torch.Generator().manual_seed(seed)
        self.n, self.M, self.mu, self.kappa, self.lo, self.hi = n, M, mu, kappa, lo, hi
        i = torch.arange(n); t = 2*math.pi*i/n
        self.xs = 0.8*torch.sin(t) + 0.4*torch.cos(2*t+0.7) + 0.2*torch.sin(3*t)   # гладкий периодический x*
        zig = (-1.0)**i                                                             # знакопеременный зигзаг
        c = torch.randn(M, 4, generator=g)
        env = sum(c[:, j:j+1]*torch.cos((j+1)*t + j)[None] for j in range(4))       # гладкая огибающая
        A = amp*zig[None]*(1 + 0.5*env) + noise*torch.randn(M, n, generator=g)
        self.lw = torch.ones(M)/M if uniform else torch.softmax(torch.randn(M, generator=g), 0)
        self.A = A - (self.lw[:, None]*A).sum(0, keepdim=True)                       # sum_m lw_m a_m = 0
        self.lam = 4*torch.sin(math.pi*torch.arange(n)/n)**2                         # спектр D^T D
        self.L0 = mu + 4*kappa                                                       # L(grad f0)
        self.sa2 = (self.A**2).sum(1).max().item()                                   # max ||a_m||^2
    def F(self, x):
        y = x - self.xs; Dy = torch.roll(y, -1, -1) - y
        f0 = 0.5*self.mu*(y*y).sum(-1) + 0.5*self.kappa*(Dy*Dy).sum(-1)
        return f0[..., None] + y @ self.A.T
    def Phi(self, x):            return self.F(x).max(-1).values
    def Phig(self, x, gam):      return torch.logsumexp(gam*self.F(x), -1)/gam
    def gate(self, x, gam):      return torch.softmax(gam*self.F(x), -1)
    def starts(self, B, seed):
        g = torch.Generator().manual_seed(seed)
        return self.lo + (self.hi - self.lo)*torch.rand(B, self.n, generator=g)

P = Problem()
eps = 0.005
GMAX = math.log(P.M)/eps
print(f"n={P.n}, M={P.M}, mu={P.mu}, kappa={P.kappa}, L0={P.L0:.2f}, max||a_m||^2={P.sa2:.2f}")
print("веса lambda:", P.lw.numpy().round(3), " sum lambda_m a_m =", (P.lw[:,None]*P.A).sum(0).abs().max().item())
print("F_m(x*) =", P.F(P.xs).numpy().round(14), " -> Phi(x*) =", P.Phi(P.xs).item())
print(f"eps = {eps},  gamma_max = ln M / eps = {GMAX:.1f}")
""")

md(r"""
**Численная проверка поправки.** Ищем $\arg\min\Phi_\gamma$ (L-BFGS) для разных $\gamma$ и смотрим, насколько истинное $\Phi$ в нём больше нуля.
""")
code(r"""
def argmin_Phig(Pr, gam, x0=None, iters=300):
    x = (Pr.xs + 0.3*torch.randn(Pr.n, generator=torch.Generator().manual_seed(3))) if x0 is None else x0.clone()
    x.requires_grad_(True)
    opt = torch.optim.LBFGS([x], lr=1, max_iter=iters, tolerance_grad=1e-14, tolerance_change=1e-16,
                            history_size=50, line_search_fn='strong_wolfe')
    def clos():
        opt.zero_grad(); v = Pr.Phig(x, gam); v.backward(); return v
    opt.step(clos)
    return x.detach()

Pu = Problem(uniform=True)
gams = [1, 3, 10, 30, 100, 300]
print(" gamma | uniform: Phi(argmin Phi_g), ||x-x*|| | weighted: Phi(argmin Phi_g), ||x-x*||  | ln M/gamma")
bias_w = []
for gm in gams:
    xu = argmin_Phig(Pu, gm); xw = argmin_Phig(P, gm)
    bias_w.append(P.Phi(xw).item())
    print(f"{gm:6} | {Pu.Phi(xu).item():9.2e}   {torch.norm(xu-Pu.xs).item():8.1e} | "
          f"{P.Phi(xw).item():9.2e}   {torch.norm(xw-P.xs).item():8.1e}      | {math.log(P.M)/gm:.2e}")
print("grad Phi_gamma(x*) при uniform:", torch.func.grad(lambda x: Pu.Phig(x, 50.))(Pu.xs).norm().item())
""")
md(r"""
Вывод: в варианте условия ($\sum a_m=0$) минимум $\Phi_\gamma$ совпадает с $x^*$ при любом $\gamma$, а с весами $\lambda$ смещение $\Phi(\arg\min\Phi_\gamma)$ убывает примерно как $C/\gamma$ и всегда меньше гарантированной оценки $\ln M/\gamma$. Дальше всё делается на варианте с весами.
""")

md(r"""
**Базовые проверки.** Формула градиента $\nabla\Phi_\gamma=\mu y+\kappa D^\top Dy+\sum_m p_m a_m$ (так как $\nabla F_m=\nabla f_0(y)+a_m$, $D^\top Dy=2y_i-y_{i-1}-y_{i+1}$) сверяется с autograd, а двусторонняя оценка $\max F\le\Phi_\gamma\le\max F+\ln M/\gamma$ — на случайных точках.
""")
code(r"""
def grad_analytic(Pr, x, gam):
    y = x - Pr.xs
    lap = 2*y - torch.roll(y, 1, -1) - torch.roll(y, -1, -1)          # D^T D y
    return Pr.mu*y + Pr.kappa*lap + Pr.gate(x, gam) @ Pr.A
Xc = P.starts(64, 3)
for gm in [1., 30., GMAX]:
    xr = Xc.clone().requires_grad_(True)
    ga, = torch.autograd.grad(P.Phig(xr, gm).sum(), xr)
    F, Pg = P.Phi(Xc), P.Phig(Xc, gm)
    ok = bool(((Pg >= F - 1e-12) & (Pg <= F + math.log(P.M)/gm + 1e-12)).all())
    print(f"gamma={gm:6.1f}: |autograd - формула| = {(ga - grad_analytic(P, Xc, gm)).abs().max():.1e};  "
          f"max F <= Phi_g <= max F + lnM/gamma: {ok}  (наибольший зазор {(Pg - F).max():.4f} при допуске {math.log(P.M)/gm:.4f})")
""")

# ---------------- Stage 1
md(r"""
## Этап 1. Softmax-вентиль как слой

Один шаг спуска по $\Phi_\gamma$ с проекцией на куб:
$$
x_{k+1}=\Pi_{[a,b]^n}\Big(x_k-\eta_k\,\underbrace{\textstyle\sum_m p_m\nabla F_m(x_k)}_{\nabla\Phi_{\gamma_k}}\Big),\qquad p=\operatorname{softmax}(\gamma_kF(x_k)).
$$
Это в точности слой нейросети: «логиты» $F_m(x)$ → softmax-вентиль (как в mixture-of-experts или во внимании) → взвешенная сумма «экспертов» $\nabla F_m$ → остаточная связь $x-\eta(\cdot)$ → нелинейность-проекция (clamp). $K$ шагов — сеть из $K$ слоёв с общими весами задачи и собственными гиперпараметрами $(\gamma_k,\eta_k)$.

Ручное расписание: $\gamma_k=\min(\gamma_{\max},\gamma_0q^k)\to\gamma_{\max}=\ln M/\varepsilon$, шаг выбирается из гладкости $\Phi_\gamma$: $L_\gamma\le L_0+\gamma\max_m\|a_m\|^2$, $\eta_k=1/L_{\gamma_k}$.
""")
code(r"""
class GateStep(torch.nn.Module):
    # Один слой: x -> clamp(x - eta * K(grad Phi_gamma(x))). kernel=None — обычный градиент.
    def __init__(self, problem, kernel=None):
        super().__init__(); self.P = problem; self.kernel = kernel
    def forward(self, x, gamma, eta, create_graph=False):
        if not x.requires_grad: x = x.requires_grad_(True)
        g, = torch.autograd.grad(self.P.Phig(x, gamma).sum(), x, create_graph=create_graph)
        d = g if self.kernel is None else self.kernel(g)
        return (x - eta*d).clamp(self.P.lo, self.P.hi), g

def run(step, x0, gam_fn, eta_fn, K, record=False):
    # Прогон без графа (для оценки). Возвращает x и историю.
    x = x0.clone(); H = {'phi': [], 'g': [], 'x': [], 'ent': []}
    for k in range(K):
        gm = gam_fn(k)
        xn, g = step(x.detach(), gm, eta_fn(k))
        x = xn.detach()
        H['phi'].append(step.P.Phi(x).mean().item())
        if record:
            H['g'].append(g.detach().clone()); H['x'].append(x.clone())
            p = step.P.gate(x, gm); H['ent'].append(torch.exp(-(p*torch.log(p+1e-300)).sum(-1)).mean().item())
    return x, H

hand_gam = lambda k, g0=1., q=1.05: min(GMAX, g0*q**k)
hand_eta = lambda k: 1/(P.L0 + hand_gam(k)*P.sa2)
plain = GateStep(P)
x0 = P.starts(16, 1)
_, Hh = run(plain, x0, hand_gam, hand_eta, 3000, record=True)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
ax[0].semilogy(Hh['phi']); ax[0].axhline(min(bias_w), ls=':', c='gray')
ax[0].set(title=r'$\Phi(x_k)$, ручное расписание, обычный градиент', xlabel='k')
ax[1].semilogy([hand_gam(k) for k in range(3000)], label=r'$\gamma_k$')
ax[1].semilogy([hand_eta(k) for k in range(3000)], label=r'$\eta_k$'); ax[1].legend(); ax[1].set_title('расписания')
ax[2].plot(Hh['ent']); ax[2].axhline(P.M, ls=':', c='gray')
ax[2].set(title=r'эффективное число активных ветвей $e^{H(p)}$', xlabel='k')
plt.tight_layout(); plt.show()
print("Phi после 3000 шагов:", Hh['phi'][-1])
""")
md(r"""
Голый softmax-слой с «безопасным» ручным шагом быстро сбрасывает $\Phi$ с ~40 до ~1.4, но потом почти останавливается: шаг $1/(L_0+\gamma\|a\|^2)$ при $\gamma\to\gamma_{\max}$ падает до $3\cdot10^{-4}$, и за 3000 шагов $\Phi$ доходит лишь до $\approx1$ (пунктир — смещение $\Phi_\gamma$, к которому надо прийти). Эффективное число активных ветвей $e^{H(p)}$ медленно растёт (~2.7 из $M=8$): итерации только начинают подходить к точке, где активны все ветви. Почему уменьшение шага неизбежно и почему оно губит сходимость, разобрано в этапе 2; что с этим делать — в этапе 3.

### Мягкий вентиль против жёсткого $\arg\max$ у ребра переключения

Двумерная иллюстрация: $F_m(x)=\frac{\mu}{2}\|x\|^2+\langle a_m,x\rangle$, $a_1=(1,2)$, $a_2=(1,-2)$, $a_3=(-2,0)$. Ребро ветвей 1 и 2 — прямая $x_2=0$, минимум в нуле (стык трёх ветвей).
""")
code(r"""
A2 = torch.tensor([[1., 2.], [1., -2.], [-2., 0.]]); mu2 = 0.2
F2 = lambda x: 0.5*mu2*(x*x).sum(-1, keepdim=True) + x @ A2.T
def traj2(mode, gam=None, eta=0.15, K=60, x0=(3.0, 0.35)):
    x = torch.tensor(x0); T = [x.clone()]
    for _ in range(K):
        f = F2(x)
        p = torch.nn.functional.one_hot(f.argmax(), 3).double() if mode == 'hard' else torch.softmax(gam*f, -1)
        x = x - eta*(mu2*x + p @ A2); T.append(x.clone())
    return torch.stack(T).numpy()
g1, g2 = np.meshgrid(np.linspace(-1, 3.5, 300), np.linspace(-1.2, 1.2, 200))
XY = torch.tensor(np.stack([g1, g2], -1))
Z = F2(XY).max(-1).values.numpy()
cases = [('hard', None, r'жёсткий $\arg\max$ (субградиент)'),
         ('soft', 3., r'мягкий вентиль, $\gamma=3$'),
         ('soft', 60., r'мягкий вентиль, $\gamma=60$, тот же $\eta$')]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for a, (mode, gm, title) in zip(ax, cases):
    a.contour(g1, g2, Z, 25, cmap='Greys', linewidths=.6)
    a.axhline(0, c='r', lw=.8, ls='--')
    T = traj2(mode, gm); a.plot(T[:, 0], T[:, 1], '.-', c='C0', lw=1, ms=3); a.plot(0, 0, 'r*', ms=12)
    a.set(title=title, xlabel='$x_1$', ylabel='$x_2$', xlim=(-1, 3.5), ylim=(-1.2, 1.2))
plt.tight_layout(); plt.show()
""")
md(r"""
Тот же эффект в исходной $n$-мерной задаче: проекция траекторий на плоскость двух соседних координат $(x_0,x_1)$ (зигзаг $a_m$ двигает их в противофазе).
""")
code(r"""
xs0 = P.starts(1, 7)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for gm, eta, lab in [(3., 1/P.L0, r'$\gamma=3,\ \eta=1/L_0$'), (GMAX, 1/P.L0, r'$\gamma=\gamma_{\max},\ \eta=1/L_0$'),
                     (GMAX, 1/(P.L0+GMAX*P.sa2), r'$\gamma=\gamma_{\max},\ \eta=1/L_\gamma$')]:
    _, H = run(plain, xs0, lambda k: gm, lambda k: eta, 400, record=True)
    X = torch.cat(H['x']).numpy()
    ax[0].plot(X[:, 0], X[:, 1], '.-', lw=.6, ms=2, label=lab)
    ax[1].semilogy(H['phi'], label=lab)
ax[0].plot(P.xs[0], P.xs[1], 'r*', ms=14); ax[0].set(xlabel='$x_0$', ylabel='$x_1$', title='проекция траектории')
ax[0].legend(fontsize=8); ax[1].legend(fontsize=8); ax[1].set(title=r'$\Phi(x_k)$', xlabel='k')
plt.tight_layout(); plt.show()
""")
md(r"""
**Ответ на вопрос этапа 1.** Жёсткий выбор $\arg\max$ даёт разрывное поле направлений: по разные стороны ребра градиент скачком переключается с $\nabla F_1$ на $\nabla F_2$, их разность $a_1-a_2$ поперёк ребра не исчезает при приближении к нему. Поэтому субградиентный метод с постоянным шагом **прыгает через ребро** («дребезг», chattering) с амплитудой $\sim\eta\|a_1-a_2\|$ и продвигается вдоль ребра медленно. Мягкий вентиль в полосе ширины $\sim1/\gamma$ вокруг ребра даёт **выпуклую комбинацию** $p_1\nabla F_1+p_2\nabla F_2$ с непрерывно меняющимися весами. Поперечные составляющие гасятся, и траектория **скользит вдоль ребра** (дискретный аналог скользящего режима Филиппова). Направление $\nabla\Phi_\gamma$ — это элемент $\varepsilon$-субдифференциала $\Phi$ с $\varepsilon\approx\ln M/\gamma$: мягкий вентиль «видит» сразу все почти активные ветви, а жёсткий только одну. Цена — смещение $\le\ln M/\gamma$ и кривизна $\sim\gamma$ поперёк ребра: на третьей картинке при большом $\gamma$ и том же шаге полоса сглаживания уже уже шага, и вентиль снова ведёт себя как жёсткий (это и есть этап 2).
""")

# ---------------- Stage 2
md(r"""
## Этап 2. Диагностика неудачи при большом $\gamma$

Берём $\gamma=\gamma_{\max}$ и «естественный» шаг $\eta=1/L_0$, подобранный под гладкую часть $f_0$.
""")
code(r"""
x0 = P.starts(16, 1)
res = {}
for gm in [3., 30., GMAX]:
    _, H = run(plain, x0, lambda k: gm, lambda k: 1/P.L0, 1500, record=True)
    res[gm] = H
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for gm, H in res.items():
    ax[0].semilogy(H['phi'], label=fr'$\gamma={gm:.0f}$')
ax[0].set(title=r'$\Phi(x_k)$ при $\eta=1/L_0$', xlabel='k'); ax[0].legend()
H = res[GMAX]
dx = [torch.norm(H['x'][k+1]-H['x'][k], dim=-1).mean().item() for k in range(len(H['x'])-1)]
ax[1].semilogy(dx, c='C2'); ax[1].set(title=r'$\|x_{k+1}-x_k\|$ при $\gamma_{\max}$ — не затухает', xlabel='k')
ax[2].plot(range(1400, 1440), H['phi'][1400:1440], '.-'); ax[2].set(title=r'$\Phi(x_k)$ крупно: осцилляции', xlabel='k')
plt.tight_layout(); plt.show()
""")
md(r"""
### Спектр $\mathrm{FFT}(\nabla\Phi_\gamma)$

Считаем $|\widehat{g}_\omega|^2$ — спектр градиента по координатам ($\omega$ — номер гармоники на цикле из $n$ точек), усреднённый по последним 300 итерациям и по стартам. Отдельно — спектр по времени для проекции $x_k$ на зигзаг $(-1)^i$.
""")
code(r"""
def grad_spectrum(H, last=300):
    G = torch.stack(H['g'][-last:])               # (T, B, n)
    S = (torch.fft.rfft(G, dim=-1).abs()**2).mean((0, 1))
    return (S/S.sum()).numpy()
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
w = np.arange(P.n//2+1)
for gm, H in res.items():
    ax[0].semilogy(w, grad_spectrum(H), '.-', label=fr'$\gamma={gm:.0f}$')
ax[0].axvline(P.n/2, c='r', ls=':'); ax[0].set(title=r'спектр $|\widehat{\nabla\Phi_\gamma}|^2$ по координатам', xlabel=r'частота $\omega$ (n/2 = Найквист)'); ax[0].legend()
zig = (-1.0)**torch.arange(P.n)
H = res[GMAX]
proj = np.array([(x - P.xs) @ zig / P.n for x in H['x'][-512:]])[:, 0]
St = np.abs(np.fft.rfft(proj - proj.mean()))**2
ax[1].semilogy(np.fft.rfftfreq(512), St + 1e-30); ax[1].axvline(0.5, c='r', ls=':')
ax[1].set(title=r'спектр по времени $\langle x_k-x^*,(-1)^i\rangle$, $\gamma_{\max}$', xlabel='частота, 1/шаг')
# гессиан Phi_gamma около оптимума: максимальное собственное значение и его собственный вектор
xnear = P.xs + 0.01*torch.randn(P.n, generator=torch.Generator().manual_seed(5))
lmax = []
for gm in [1, 3, 10, 30, 100, GMAX]:
    Hs = torch.autograd.functional.hessian(lambda x: P.Phig(x, gm), xnear)
    ev, V = torch.linalg.eigh(Hs); lmax.append(ev[-1].item())
    if gm == GMAX: vtop = V[:, -1]
ax[2].loglog([1, 3, 10, 30, 100, GMAX], lmax, 'o-', label=r'$\lambda_{\max}(\nabla^2\Phi_\gamma)$')
ax[2].axhline(P.L0, ls=':', c='gray', label=r'$L_0$ (гладкая часть)')
ax[2].set(title=r'кривизна растёт $\propto\gamma$', xlabel=r'$\gamma$'); ax[2].legend()
plt.tight_layout(); plt.show()
Sv = np.abs(np.fft.rfft(vtop.numpy()))**2
print(f"доля энергии градиента на частотах >= 3n/8 при gamma_max: {grad_spectrum(res[GMAX])[3*P.n//8:].sum():.2f}")
print(f"пик спектра градиента: omega = {grad_spectrum(res[GMAX]).argmax()} (n/2 = {P.n//2})")
print(f"собственный вектор lambda_max гессиана: пик на omega = {Sv.argmax()}, доля энергии на omega >= 3n/8: {Sv[3*P.n//8:].sum()/Sv.sum():.2f}")
top = np.argsort(St[1:])[::-1][:2] + 1
print("две главные частоты по времени:", np.fft.rfftfreq(512)[top].round(3), "1/шаг (0.5 = смена знака каждый шаг, 0.25 = период 4)")
""")
md(r"""
### Кривизна в оптимуме: точная формула против численного гессиана
В $x^*$ все $F_m=0$, поэтому вентиль равномерный, $\nabla F_m(x^*)=a_m$, $\nabla^2F_m=H_0=\mu I+\kappa D^\top D$. Подставляя в $\nabla^2\Phi_\gamma=\sum_m p_m\nabla^2F_m+\gamma\,\mathrm{Cov}_p(\nabla F)$, получаем **точно**
$$
\nabla^2\Phi_\gamma(x^*)=H_0+\gamma\,C,\qquad C=\frac1M\sum_m a_ma_m^\top-\bar a\bar a^\top,\quad \bar a=\frac1M\sum_m a_m,
$$
откуда $\lambda_{\max}\le L_0+\gamma\lambda_{\max}(C)$ и устойчивый шаг $\eta<2/\lambda_{\max}\sim 2/(\gamma\lambda_{\max}(C))$.
""")
code(r"""
n = P.n
S = torch.roll(torch.eye(n), -1, 0)                       # (S y)_i = y_{i+1}
D = S - torch.eye(n)
H0 = P.mu*torch.eye(n) + P.kappa*D.T @ D
abar = P.A.mean(0)
C = P.A.T @ P.A / P.M - torch.outer(abar, abar)
evC, VC = torch.linalg.eigh(C); lamC = evC[-1].item()
print(f"lambda_max(C) = {lamC:.3f}  (грубая оценка max||a_m||^2 = {P.sa2:.3f});  "
      f"собственный вектор lambda_max(C) — частота omega = {int(np.abs(np.fft.rfft(VC[:, -1].numpy())).argmax())}")
print(" gamma | численный гессиан | формула H0+gC | оценка L0+g*lam(C) | устойчивый шаг 2/lambda_max")
for gm in [1., 10., 100., GMAX]:
    Hn = torch.autograd.functional.hessian(lambda x: P.Phig(x, gm), P.xs)
    ln = torch.linalg.eigvalsh(Hn)[-1].item(); lf = torch.linalg.eigvalsh(H0 + gm*C)[-1].item()
    print(f"{gm:6.0f} | {ln:17.3f} | {lf:13.3f} | {P.L0 + gm*lamC:18.3f} | {2/ln:.2e}")
print(f"для сравнения 1/L0 = {1/P.L0:.3f}; минимальная кривизна lambda_min(H0) = {torch.linalg.eigvalsh(H0)[0].item():.3f} = mu")
""")
md(r"""
Формула совпадает с численным гессианом до всех напечатанных знаков, а оценка $L_0+\gamma\lambda_{\max}(C)$ почти точна. Старший собственный вектор $C$ лежит на частоте $\omega=20$, в той же высокочастотной полосе, что и пик спектра градиента. При $\gamma_{\max}$ кривизна $\approx558$ против минимальной $\mu=0.05$: обусловленность $\approx1.1\cdot10^4$, а устойчивый шаг $3.6\cdot10^{-3}$ в 70 раз меньше $1/L_0$.

Попутно выяснилось, что «безопасный» ручной шаг из этапа 1 построен по грубой оценке $\max_m\|a_m\|^2=8.1$ вместо $\lambda_{\max}(C)=1.33$ и поэтому примерно в 6 раз осторожнее необходимого. На выводы это не влияет: даже точный устойчивый шаг даёт обусловленность $\sim10^4$, и честный перебор шагов ниже это подтверждает.
""")
md(r"""
### Почему уменьшение шага не решает проблему
Перебираем шаг от $1/L_0$ до «безопасного» $1/L_\gamma$ при $\gamma=\gamma_{\max}$, по 3000 итераций.
""")
code(r"""
etas = np.geomspace(1/(P.L0 + GMAX*P.sa2), 1/P.L0, 9)
fin, amp = [], []
for eta in etas:
    _, H = run(plain, x0, lambda k: GMAX, lambda k: eta, 3000)
    tail = np.array(H['phi'][-200:]); fin.append(tail.mean()); amp.append(tail.max() - tail.min())
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.loglog(etas, fin, 'o-', label=r'средний $\Phi$ на последних 200 шагах')
ax.loglog(etas, np.array(amp) + 1e-16, 's--', label='размах колебаний')
ax.axhline(math.log(P.M)/GMAX, c='gray', ls=':', label=r'$\varepsilon$')
ax.set(xlabel=r'$\eta$', title=r'$\gamma=\gamma_{\max}$, 3000 шагов'); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
for e, f, a in zip(etas, fin, amp): print(f"eta={e:.2e}:  Phi={f:.3e}  размах={a:.1e}")
""")
md(r"""
**Механизм.**

1. При большом $\gamma$ гессиан $\nabla^2\Phi_\gamma=\sum p_m\nabla^2F_m+\gamma\,\mathrm{Cov}_p(\nabla F)$ получает огромную добавку $\gamma\,\mathrm{Cov}_p(a)$ (график: $\lambda_{\max}\propto\gamma$). Разности $a_m-a_l$ почти чистый зигзаг, поэтому старший собственный вектор сосредоточен в полосе у частоты Найквиста: зигзаг $(-1)^i$, промодулированный гладкой огибающей с гармониками до 4-й, занимает частоты $\omega\in[n/2-4,\,n/2]$ (на графике пики на $\omega=20$ и $23$ при $n/2=24$, и 96% энергии градиента выше $3n/8$). Там же сидит и самая жёсткая мода гладкой части: собственные значения $f_0$ равны $\mu+4\kappa\sin^2(\pi\omega/n)$, максимум тоже при $\omega=n/2$.
2. При $\eta>2/\lambda_{\max}$ эта мода неустойчива: множитель $1-\eta\lambda<-1$, и линейная мода меняла бы знак на каждом шаге. Нелинейно колебание не уходит в бесконечность, а насыщается: softmax переключается между ветвями (при $\gamma=\gamma_{\max}$ он почти жёсткий), и возникает **периодический предельный цикл** вокруг стыка ветвей с размахом $\sim\eta\,\|a_m-a_l\|$, то есть дребезг из этапа 1 в $n$ измерениях. Спектр по времени это подтверждает: линии ровно на частотах $1/2$ (смена знака каждый шаг) и $1/4$ (цикл из 4 шагов по нескольким ветвям), а не размытый шум. По координатам этот цикл и есть высокочастотный пик $\mathrm{FFT}(\nabla\Phi_\gamma)$.
3. **Уменьшение шага.** Устойчивость требует $\eta<2/\lambda_{\max}\sim 1/(\gamma\|a\|^2)$, а скорость сходимости гладких низкочастотных мод определяется самой маленькой кривизной $\sim\mu$, то есть числом шагов $\sim\lambda_{\max}/\mu\sim\gamma\|a\|^2/\mu$. Число обусловленности растёт линейно по $\gamma\sim1/\varepsilon$. Меньший шаг убирает осцилляцию, но в той же пропорции замедляет все остальные моды. График показывает U-образную зависимость: справа (большие $\eta$) $\Phi$ упирается в уровень дребезга, размах колебаний $\propto\eta$; слева (малые $\eta$) колебания меньше, но метод не успевает сойтись. Лучший скалярный шаг — лишь компромисс: за 3000 шагов он даёт $\Phi\approx6\cdot10^{-3}$, это выше $\varepsilon$, и колебания размаха $\sim\varepsilon$ при нём остаются. Ядро из этапа 3 при тех же $\gamma$ выходит на уровень $1.4\cdot10^{-3}$ (смещение $\Phi_{\gamma_{\max}}$) примерно за 400 шагов. Проблема **спектральная**: нужен шаг, разный для разных частот (маленький на высоких, большой на низких), то есть предобуславливатель, а не меньший скаляр. Это мотивирует этап 3.
""")

# ---------------- Stage 3
md(r"""
## Этап 3. Адаптивное ядро = внимание над координатами

По мотивам свёрточного градиентного спуска (Есаулов, 2025) направление берётся как циклическая свёртка градиента с ядром: $d=C(w)\,g$, где $C(w)$ — циркулянт. Через БПФ: $d=\mathcal F^{-1}\big(W\odot\mathcal F g\big)$, $W=\mathcal F w$.

**Конструкция $w=w(g)$.**

1. Шероховатость градиента (нормированное отношение Рэлея для $D^\top D$, считается через БПФ):
$h(g)=\dfrac{\sum_\omega\lambda_\omega|\hat g_\omega|^2}{4\sum_\omega|\hat g_\omega|^2}\in[0,1]$, $\lambda_\omega=4\sin^2(\pi\omega/n)$. Для гладкого $g$ $h\approx0$, для зигзага $h\approx1$.
2. Ширина ядра $\sigma(g)=s_0+s_1h(g)$: чем шероховатее градиент, тем шире усреднение.
3. Веса внимания по относительному сдвигу: $\beta_s=\operatorname{softmax}_s\!\big(-\rho(s)^2/2\sigma(g)^2\big)$, $\rho(s)=\min(s,n-s)$ — циклическое расстояние.
4. Ядро $w=(1-r)\,\delta_0+r\,\beta\star\tilde\beta$, то есть в частотах $W_\omega=(1-r)+r\,|\hat\beta_\omega|^2$; итог $d=(1-r)g+r\,B^\top Bg$, $B=C(\beta)$.

**(a) Дифференцируемость.** $\hat g=\mathcal Fg$ линейно, $h$ — отношение квадратичных форм (гладко при $g\ne0$), $\sigma$ аффинна по $h$, softmax и $|\cdot|^2$ гладки, $\mathcal F^{-1}$ линейно. При $g=0$ полагаем $d=0$; это непрерывно, так как $\|d\|\le\|g\|$ (см. ниже). Значит, через ядро проходит обратное распространение, и его параметры $(s_0,s_1,r)$ тоже можно обучать.

**(b) Коэрцитивность. Утверждение:** $(1-r)\|g\|^2\le\langle d,g\rangle\le\|g\|^2$ для любого $g$, и, следовательно, $\langle d,g\rangle>0$ при $g\ne0$, $r<1$.

*Доказательство.* $\beta$ вещественно, поэтому $|\hat\beta_\omega|=|\hat\beta_{n-\omega}|$, $W$ вещественно и чётно, и $d$ вещественно. По Парсевалю
$\langle d,g\rangle=\frac1n\sum_\omega W_\omega|\hat g_\omega|^2$. Поскольку $\beta_s\ge0$ и $\sum_s\beta_s=1$, имеем $0\le|\hat\beta_\omega|=\big|\sum_s\beta_se^{-2\pi i\omega s/n}\big|\le1$, откуда $1-r\le W_\omega\le1$. Подставляя и снова применяя Парсеваль ($\frac1n\sum|\hat g_\omega|^2=\|g\|^2$), получаем обе оценки. Зависимость $W$ от $g$ роли не играет: оценка верна при каждом фиксированном $W$. $\square$

*Следствие (убывание).* Для $L$-гладкой $\Phi_\gamma$: $\Phi_\gamma(x-\eta d)\le\Phi_\gamma(x)-\eta\langle g,d\rangle+\frac{L\eta^2}2\|d\|^2\le\Phi_\gamma(x)-\eta\big(1-r-\tfrac{L\eta}{2}\big)\|g\|^2$. Это направление спуска, и при $\eta<2(1-r)/L$ гарантировано убывание. В матричной форме $d=Sg$, $S=(1-r)I+rB^\top B\succ0$, то есть это предобусловленный градиент с адаптивной SPD-матрицей.

**(c) Сложность.** Два rfft/irfft по $O(n\log n)$, $h(g)$ за $O(n)$, softmax по $n$ сдвигам за $O(n)$, $\hat\beta$ ещё одно БПФ. Итого $O(n\log n)$ на шаг без явного построения $n\times n$ матрицы.

### Интерпретация как слой самовнимания
* **Токены** — координаты $i=0..n-1$ (позиции на цикле), **значения** $v_j=g_j$.
* **Запросы и ключи** — позиционные: $\mathrm{score}(i,j)=\langle q_i,k_j\rangle=-\rho(i-j)^2/2\sigma^2$ (это относительное позиционное смещение, как ALiBi/RPE в трансформерах). **Температура** $\sigma(g)$ задаётся глобальным «контекстом» $h(g)$, сжатой сводкой всей последовательности (аналог CLS-токена). Так что $w$ зависит от $g$: внимание адаптивное.
* **Матрица внимания** $B_{ij}=\operatorname{softmax}_j\mathrm{score}(i,j)=\beta_{(i-j)\bmod n}$ не зависит от $i$ при фиксированном сдвиге $i-j$, значит, $B$ циркулянт, и **внимание есть свёртка**: $(Bg)_i=\sum_j\beta_{i-j}g_j$. Поэтому его можно считать БПФ.
* $B^\top B$ — проход «собрать — разнести обратно» (симметризация), а $(1-r)I+r(\cdot)$ — **остаточная связь**, как в трансформере. Именно эта структура даёт положительную определённость. Обычное контентное внимание ($q_i\cdot k_j$ зависит от $g_i,g_j$) стоило бы $O(n^2)$ и коэрцитивность не гарантировало бы.
* **Почему свёртка уместна.** $f_0$ трансляционно инвариантна на цикле ($D$ циклическая), её гессиан $\mu I+\kappa D^\top D$ — циркулянт, диагонализуемый БПФ, а значит, и идеальный предобуславливатель (обратный гессиан) тоже циркулянт, то есть низкочастотный фильтр. Ограничение на относительные позиции ничего не теряет для гладкой части и даёт $O(n\log n)$.
* **Смысл «внимания между координатами».** Координата $i$ смотрит на соседей и усредняет их градиенты. Когда градиент рваный (переключение ветвей даёт знакопеременный зигзаг), внимание расплывается, соседние $\pm$ взаимно гасятся, и высокочастотная неустойчивая мода из этапа 2 подавляется. Когда градиент гладкий, $\sigma\to s_0$, внимание сосредоточено на самой координате, и $d\approx g$. Координаты «договариваются», какая часть градиента — сигнал, а какая — дребезг.
""")
code(r"""
class AttentionKernel(torch.nn.Module):
    # d = (1-r) g + r * B^T B g,  B = circ(beta(g)),  beta = softmax по сдвигам (внимание с отн. позициями).
    def __init__(self, n, s0=0.5, s1=4.0, r=0.97, learn=False):
        super().__init__()
        k = torch.arange(n)
        self.register_buffer('rho2', torch.minimum(k, n - k).double()**2)
        self.register_buffer('lam', (4*torch.sin(math.pi*k/n)**2)[:n//2+1])
        self.n = n
        par = lambda v: torch.nn.Parameter(torch.tensor(float(v))) if learn else torch.tensor(float(v))
        self.ls0, self.ls1 = par(math.log(s0)), par(math.log(s1))
        self.lr = par(math.log(r/(1-r)))
    def weights(self, g):
        G = torch.fft.rfft(g); E = G.abs()**2
        h = (self.lam*E).sum(-1)/(4*E.sum(-1) + 1e-300)              # шероховатость, [0,1]
        sig = self.ls0.exp() + self.ls1.exp()*h
        beta = torch.softmax(-self.rho2/(2*sig[..., None]**2), -1)     # строка внимания по сдвигам
        r = torch.sigmoid(self.lr)
        W = (1 - r) + r*torch.fft.rfft(beta).abs()**2                  # отклик в частотах, в [1-r, 1]
        return G, W, h, beta
    def forward(self, g):
        G, W, _, _ = self.weights(g)
        return torch.fft.irfft(W*G, self.n)
    def describe(self):                       # параметры ядра, если они обучаемые
        if not isinstance(self.ls0, torch.nn.Parameter): return {}
        return dict(s0=self.ls0.exp().item(), s1=self.ls1.exp().item(), r=torch.sigmoid(self.lr).item())

ker = AttentionKernel(P.n)
r = torch.sigmoid(ker.lr).item()
# (b) коэрцитивность: случайные, гладкие, зигзаговые и реальные градиенты
gen = torch.Generator().manual_seed(11)
tests = {'случайные': torch.randn(20000, P.n, generator=gen),
         'гладкие': torch.cumsum(torch.randn(5000, P.n, generator=gen), -1),
         'зигзаг': ((-1.0)**torch.arange(P.n))*(1 + 0.3*torch.randn(5000, P.n, generator=gen)),
         'реальные ∇Φγ': torch.cat(res[GMAX]['g'][-200:])}
for name, g in tests.items():
    ratio = (ker(g)*g).sum(-1)/(g*g).sum(-1)
    print(f"{name:14s}: <d,g>/||g||^2 в [{ratio.min().item():.4f}, {ratio.max().item():.4f}];  гарантия [1-r, 1] = [{1-r:.4f}, 1]")
# (a) дифференцируемость: gradcheck
kl = AttentionKernel(P.n, learn=True)
gtest = torch.randn(3, P.n, generator=gen, requires_grad=True)
print("gradcheck по g:", torch.autograd.gradcheck(lambda g: kl(g), (gtest,)))
from torch.func import functional_call
print("gradcheck по (s0,s1,r):", torch.autograd.gradcheck(
    lambda a, b, c: functional_call(kl, {'ls0': a, 'ls1': b, 'lr': c}, (gtest.detach(),)),
    tuple(p.detach().clone().requires_grad_() for p in (kl.ls0, kl.ls1, kl.lr))))
""")
code(r"""
# частотный отклик для гладкого и рваного градиента + (c) время работы против плотного внимания
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
gs = torch.stack([tests['гладкие'][0], tests['зигзаг'][0], res[GMAX]['g'][-1][0], res[3.]['g'][-1][0]])
labels = ['гладкий g', 'зигзаг g', r'реальный $\nabla\Phi_\gamma$, $\gamma_{\max}$', r'реальный $\nabla\Phi_\gamma$, $\gamma=3$']
_, W, h, _ = ker.weights(gs)
for Wi, hi, lab in zip(W, h, labels):
    ax[0].plot(Wi.numpy(), label=f'{lab} (h={hi:.2f})')
ax[0].set(title=r'отклик $W_\omega(g)$ адаптивного ядра', xlabel=r'$\omega$'); ax[0].legend(fontsize=8)

def dense_attention(g, beta):           # то же внимание, но явной матрицей n x n: O(n^2)
    n = g.shape[-1]; idx = (torch.arange(n)[:, None] - torch.arange(n)[None]) % n
    B = beta[idx]; return (1 - r)*g + r*(B.T @ (B @ g))
ns, tf, td = [2**p for p in range(6, 15)], [], []
for n in ns:
    kn = AttentionKernel(n); g = torch.randn(n)
    t = time.perf_counter(); [kn(g) for _ in range(20)]; tf.append((time.perf_counter() - t)/20)
    if n <= 2**12:
        _, _, _, beta = kn.weights(g)
        d1 = kn(g); d2 = dense_attention(g, beta)
        t = time.perf_counter(); [dense_attention(g, beta) for _ in range(3)]; td.append((time.perf_counter() - t)/3)
        if n == 256: print("БПФ-версия совпадает с плотным вниманием:", torch.allclose(d1, d2, atol=1e-12))
ax[1].loglog(ns, tf, 'o-', label='БПФ, O(n log n)'); ax[1].loglog(ns[:len(td)], td, 's-', label=r'плотная матрица, O(n$^2$)')
ax[1].loglog(ns, tf[0]*np.array(ns)*np.log(ns)/(ns[0]*np.log(ns[0])), 'k:', lw=.8, label='∝ n log n')
ax[1].set(xlabel='n', ylabel='сек на применение', title='стоимость'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")
md(r"""
### Ядро в работе
Сравнение при фиксированном $\gamma$ и одинаковом шаге $\eta=1/L_0$ (для ядра безопасная граница $\eta<2(1-r)/L$ формально мала, но реальный $W$ подавляет именно жёсткие моды, поэтому крупный шаг устойчив).
""")
code(r"""
katt = GateStep(P, kernel=ker)
x0 = P.starts(16, 1)
rows = []
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for j, gm in enumerate([10., 100., GMAX]):
    _, Hp = run(plain, x0, lambda k: gm, lambda k: 1/P.L0, 2000)
    _, Hs = run(plain, x0, lambda k: gm, lambda k: 1/(P.L0 + gm*P.sa2), 2000)
    _, Hk = run(katt, x0, lambda k: gm, lambda k: 1/P.L0, 2000, record=(gm == GMAX))
    ax[j].semilogy(Hp['phi'], label=r'градиент, $\eta=1/L_0$')
    ax[j].semilogy(Hs['phi'], label=r'градиент, $\eta=1/L_\gamma$')
    ax[j].semilogy(Hk['phi'], label=r'внимание-ядро, $\eta=1/L_0$')
    ax[j].set(title=fr'$\gamma={gm:.0f}$', xlabel='k'); ax[j].legend(fontsize=8)
    rows.append((gm, Hp['phi'][-1], Hs['phi'][-1], Hk['phi'][-1]))
    if gm == GMAX: Hk_max = Hk
plt.tight_layout(); plt.show()
print(" gamma |  grad 1/L0  | grad 1/L_g | kernel 1/L0   (Phi после 2000 шагов)")
for gm, a, b, c in rows: print(f"{gm:6.0f} | {a:10.3e} | {b:10.3e} | {c:10.3e}")
plt.figure(figsize=(6, 3.5))
plt.semilogy(w, grad_spectrum(res[GMAX]), '.-', label=r'$g$, обычный спуск')
Dk = torch.stack([ker(g) for g in Hk_max['g'][-300:]])
Sd = (torch.fft.rfft(Dk, dim=-1).abs()**2).mean((0, 1)); plt.semilogy(w, (Sd/Sd.sum()).numpy(), '.-', label=r'$d=C(w)g$, с ядром')
plt.axvline(P.n/2, c='r', ls=':'); plt.title(r'спектр направления на $\gamma_{\max}$'); plt.xlabel(r'$\omega$'); plt.legend(); plt.tight_layout(); plt.show()
""")
md(r"""
Ядро-внимание снимает высокочастотный пик, и при том же крупном шаге $1/L_0$ метод не дребезжит, а сходится на порядки точнее обоих вариантов обычного градиента. Обычный градиент либо колеблется (большой шаг), либо застревает (безопасный шаг).
""")

md(r"""
### Честное сравнение и ablation ядра
Выше ядро и градиент шли с заранее выбранными шагами. Теперь **шаг подбирается отдельно для каждого метода**: перебор $\eta$ по сетке на настроечной выборке (32 старта), критерий — $\Phi$ после 500 шагов с расписанием $\gamma_k=\min(\gamma_{\max},1.05^k)$. Итог считается на **другой** выборке (64 старта). Так же проверяем, что именно в ядре работает:
* **адаптивная ширина** $\sigma(g)=s_0+s_1h(g)$ против **фиксированной** ($s_1=0$) при разных $\sigma$;
* вклад остаточной связи: $r=0.97$ против $r=0.8$.
""")
code(r"""
X_tune, X_chk = P.starts(32, 2024), P.starts(64, 4048)
g_fast = lambda k: min(GMAX, 1.05**k)
ETAS = np.geomspace(0.005, 3.0, 11)
def score(kernel, eta, X, Ks=(200, 500)):
    st = GateStep(P, kernel); x = X.clone(); out = {}
    for k in range(max(Ks)):
        x, _ = st(x.detach(), g_fast(k), eta); x = x.detach()
        if k + 1 in Ks: out[k + 1] = P.Phi(x).mean().item()
    return out
def tune(kernel, etas=ETAS, X=X_tune, K=500):
    sc = np.array([score(kernel, e, X, (K,))[K] for e in etas])
    return etas[int(np.nanargmin(np.log(sc)))], sc
ablation = {'обычный градиент': None,
            'адаптивное ядро (s0=0.5, s1=4, r=0.97)': AttentionKernel(P.n),
            'фикс. ширина sigma=0.5': AttentionKernel(P.n, s0=0.5, s1=1e-12),
            'фикс. ширина sigma=1.5': AttentionKernel(P.n, s0=1.5, s1=1e-12),
            'фикс. ширина sigma=2.5': AttentionKernel(P.n, s0=2.5, s1=1e-12),
            'фикс. ширина sigma=4.5': AttentionKernel(P.n, s0=4.5, s1=1e-12),
            'адаптивное, r=0.8': AttentionKernel(P.n, r=0.8)}
t0 = time.time(); TUNED = {}
fig, ax = plt.subplots(figsize=(7.5, 4))
print("метод".ljust(42) + "лучший eta | Phi_200 (новые старты) | Phi_500 (новые старты)")
for name, kr in ablation.items():
    eta_b, sc = tune(kr); r_ = score(kr, eta_b, X_chk)
    TUNED[name] = (eta_b, r_)
    ax.loglog(ETAS, sc, 'o-', ms=3, label=name)
    print(f"{name:42s}{eta_b:9.3f}  | {r_[200]:18.3e}    | {r_[500]:18.3e}")
ax.set(xlabel=r'$\eta$', ylabel=r'$\Phi$ после 500 шагов (настройка)', title='подбор шага для каждого метода'); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
print(f"время: {time.time() - t0:.0f} c")
""")
md(r"""
Выводы (числа выше):
* **Ядро нужно.** Даже с подобранным шагом обычный градиент даёт $\Phi_{500}\approx5.4\cdot10^{-2}$, адаптивное ядро — $2.2\cdot10^{-3}$, то есть в 25 раз меньше. Подобранный шаг ядра ($0.23$) в 3.5 раза больше, чем у градиента ($0.065$): ядро гасит жёсткие частоты, и крупный шаг становится устойчивым.
* **Адаптивность ширины помогает, но умеренно.** Лучшая фиксированная ширина ($\sigma=1.5$–$2.5$) даёт $\approx3.2\cdot10^{-3}$, адаптивная — $2.2\cdot10^{-3}$, то есть примерно в 1.5 раза лучше. Основную работу делает само низкочастотное сглаживание. Адаптивность избавляет от подбора $\sigma$: слишком узкое ядро ($\sigma=0.5$) почти не сглаживает ($1.7\cdot10^{-2}$), слишком широкое ($\sigma=4.5$) режет полезные частоты ($8.2\cdot10^{-3}$), а адаптивное само подстраивает ширину под текущий градиент.
* **Остаточная связь должна быть слабой.** При $r=0.8$ на высоких частотах остаётся $1-r=0.2$ исходного градиента, этого хватает для дребезга, и результат в 6 раз хуже ($1.4\cdot10^{-2}$). При этом на коротком горизонте (200 шагов) вариант $r=0.8$ лучший: на ранней стадии, пока $\gamma$ мал, сильное сглаживание лишь замедляет. Здесь тот же компромисс «быстро сейчас или точно потом», что и в этапе 4.
""")

# ---------------- Stage 4
md(r"""
## Этап 4. Обучение оптимизатора

Развёртка $K$ шагов $x_{k+1}=\Pi\big(x_k-\eta_k\,C(w(g_k))\,g_k\big)$, $g_k=\nabla\Phi_{\gamma_k}(x_k)$, — это глубокая сеть из $K$ слоёв с общими весами. Обучаемые параметры — расписания
$$
\gamma_k=\min(\gamma_{\max},\,b\,q^k),\qquad \eta_k=\frac{\eta_0}{\sqrt{1+\delta k}},
$$
параметризованные без ограничений: $b=e^{\theta_1}$, $q=1+\mathrm{softplus}(\theta_2)$, $\eta_0=e^{\theta_3}$, $\delta=e^{\theta_4}$. Ядро внимания фиксировано (как в этапе 3), чтобы сравнение касалось именно расписаний.

Градиент потерь по $\theta$ идёт **через всю развёртку**: внутренний градиент $g_k$ берётся с `create_graph=True`, так что обратный проход дифференцирует и через $\nabla\Phi_\gamma$ (произведения гессиан-вектор), и через проекции, и через ядро (learning to learn, Andrychowicz et al., 2016).

**Функция потерь** — средний $\Phi$ после $K$ шагов по пакету случайных стартов. Чтобы горизонты разной длины были сравнимы (на длинной развёртке $\Phi$ меняется на порядки, и арифметическое среднее определяется одним-двумя худшими стартами), используем среднее в лог-шкале $\mathcal L=\mathbb E\log\Phi(x_K)$. Это то же «среднее $\Phi$», только геометрическое. Для короткого горизонта ниже есть контрольный прогон с обычным $\mathbb E\,\Phi(x_K)$: эффект тот же.

**Протокол.** Обучающие старты — новые на каждой итерации Adam (seed 100+it), валидация — отдельные 32 старта, **итоговая проверка — свежие 128 стартов** (seed 99999), не участвовавшие ни в обучении, ни в выборе.
""")
code(r"""
class LearnedOptimizer(torch.nn.Module):
    def __init__(self, problem, kernel, b=1., q=1.05, eta0=None, delta=0.01):
        super().__init__()
        self.layer = GateStep(problem, kernel); self.P = problem
        eta0 = eta0 or 1/problem.L0
        self.tb = torch.nn.Parameter(torch.tensor(math.log(b)))
        self.tq = torch.nn.Parameter(torch.tensor(math.log(math.expm1(q - 1))))
        self.te = torch.nn.Parameter(torch.tensor(math.log(eta0)))
        self.td = torch.nn.Parameter(torch.tensor(math.log(delta)))
    def params(self):
        d = dict(b=self.tb.exp().item(), q=1 + torch.nn.functional.softplus(self.tq).item(),
                 eta0=self.te.exp().item(), delta=self.td.exp().item())
        k = self.layer.kernel
        if k is not None and hasattr(k, 'describe'): d.update(k.describe())
        return d
    def schedule(self, K):
        k = torch.arange(K, dtype=torch.float64)
        q = 1 + torch.nn.functional.softplus(self.tq)
        gam = torch.clamp(torch.exp(self.tb + k*torch.log(q)), max=GMAX)
        eta = torch.exp(self.te)/torch.sqrt(1 + torch.exp(self.td)*k)
        return gam, eta
    def forward(self, x, K, train=True, trace=False):
        gam, eta = self.schedule(K); phis = []
        for k in range(K):
            if not train: x = x.detach()
            x, _ = self.layer(x, gam[k], eta[k], create_graph=train)
            if trace: phis.append(self.P.Phi(x.detach()))
        return (x, torch.stack(phis)) if trace else x

def evaluate(model, X, Ks):
    # Phi (среднее по стартам) после каждого K из Ks, за один прогон длины max(Ks).
    _, tr = model(X.clone(), max(Ks), train=False, trace=True)
    return {K: tr[K - 1].mean().item() for K in Ks}, tr.mean(1).numpy()

import copy
def fit(model, K_of_it, iters, lr=0.03, B=32, loss='log', val=None, every=10, label='', seed0=100, verbose=True):
    # Adam по параметрам расписаний. Если задан val=(X_val, K_val), каждые `every` итераций
    # считается Phi после K_val шагов на валидации (контроль на длинной дистанции);
    # возвращаются финальная модель, лучшая по валидации копия и журнал.
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = (float('inf'), -1, None); log = []; vlog = []; t0 = time.time()
    def check(it):
        nonlocal best
        v = evaluate(model, val[0], [val[1]])[0][val[1]]; vlog.append((it, v))
        if v < best[0]: best = (v, it, copy.deepcopy(model.state_dict()))
    if val is not None: check(-1)
    for it in range(iters):
        K = K_of_it(it)
        phi = model.P.Phi(model(model.P.starts(B, seed0 + it), K))
        L = torch.log(phi + 1e-12).mean() if loss == 'log' else phi.mean()
        opt.zero_grad(); L.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        log.append((it, K, L.item()))
        if val is not None and (it % every == every - 1 or it == iters - 1): check(it)
    fmt = lambda m: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.params().items()}
    if verbose: print(f"{label}: {time.time() - t0:.0f} c; финальные параметры:", fmt(model))
    best_model = None
    if val is not None:
        best_model = copy.deepcopy(model); best_model.load_state_dict(best[2])
        if verbose: print(f"   лучший по валидации чекпойнт: it={best[1]}, Phi_{val[1]}={best[0]:.3e}, параметры:", fmt(best_model))
    return model, best_model, log, vlog

K_SHORT, K_TEST = 20, 400
KS_REPORT = [20, 50, 100, 200, 400, 1000, 3000]
X_val, X_test = P.starts(32, 55555), P.starts(128, 99999)
""")
code(r"""
torch.manual_seed(0)
VAL = (X_val, K_TEST)
hand = LearnedOptimizer(P, ker)                                         # ручное расписание (та же архитектура)
short, short_es, log_short, v_short = fit(LearnedOptimizer(P, ker), lambda it: K_SHORT, 150, lr=0.05, val=VAL, every=5,
                                          label=f'короткий горизонт K={K_SHORT}')
short_mean, _, _, _ = fit(LearnedOptimizer(P, ker), lambda it: K_SHORT, 150, lr=0.05, loss='mean', label=f'K={K_SHORT}, потеря E[Phi]')
longm, _, log_long, v_long = fit(LearnedOptimizer(P, ker), lambda it: K_TEST, 100, lr=0.02, val=VAL, label=f'длинный горизонт K={K_TEST}')
curr_K = lambda it: [20, 50, 150, 400][min(it//35, 3)]
curr, curr_es, log_curr, v_curr = fit(LearnedOptimizer(P, ker), curr_K, 140, lr=0.03, val=VAL, label='наращивание 20→50→150→400')
""")
code(r"""
models = {'ручное': hand,
          f'обучено K={K_SHORT}': short,
          f'обучено K={K_SHORT}, потеря E[Φ]': short_mean,
          f'K={K_SHORT} + ранний останов по Φ_{K_TEST}': short_es,
          f'обучено K={K_TEST}': longm,
          'наращивание горизонта': curr,
          'наращивание + ранний останов': curr_es}
results, curves = {}, {}
for name, m in models.items():
    results[name], curves[name] = evaluate(m, X_test, KS_REPORT)
# обычный градиент без ядра, ручное расписание с безопасным шагом — для ориентира
_, Hb = run(plain, X_test, hand_gam, hand_eta, max(KS_REPORT))
results['без ядра, ручное (безоп. шаг)'] = {K: Hb['phi'][K - 1] for K in KS_REPORT}; curves['без ядра, ручное (безоп. шаг)'] = np.array(Hb['phi'])

hdr = "метод".ljust(36) + "".join(f"K={K:<9}" for K in KS_REPORT)
print("Свежие 128 стартов, средний Phi(x_K):\n" + hdr)
for name, r_ in results.items():
    print(name.ljust(36) + "".join(f"{r_[K]:<11.3e}" for K in KS_REPORT))
""")
code(r"""
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for name, c in curves.items():
    ax[0].semilogy(np.arange(1, len(c) + 1), c, label=name, lw=1.2)
ax[0].axvline(K_SHORT, c='k', ls=':', lw=.8); ax[0].axvline(K_TEST, c='k', ls='--', lw=.8)
ax[0].set(xscale='log', xlabel='k', title=r'$\Phi(x_k)$ на свежих стартах'); ax[0].legend(fontsize=6.5, loc='upper right')
for name in ['ручное', f'обучено K={K_SHORT}', f'обучено K={K_TEST}', 'наращивание горизонта']:
    g_, e_ = models[name].schedule(3000)
    ax[1].semilogy(g_.detach().numpy(), label=name); ax[2].semilogy(e_.detach().numpy(), label=name)
for a in ax[1:]: a.axvline(K_SHORT, c='k', ls=':', lw=.8); a.axvline(K_TEST, c='k', ls='--', lw=.8); a.set(xscale='log', xlabel='k')
ax[1].set_title(r'обученные $\gamma_k$'); ax[2].set_title(r'обученные $\eta_k$'); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.show()
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
for lg, lab in [(log_short, f'K={K_SHORT}'), (log_long, f'K={K_TEST}'), (log_curr, 'наращивание')]:
    ax[0].plot([l[2] for l in lg], label=lab)
ax[0].set(xlabel='итерация Adam', ylabel=r'$\mathbb{E}\log\Phi(x_K)$', title='обучающая потеря (на своём горизонте K)'); ax[0].legend()
for vl, lab in [(v_short, f'обучение на K={K_SHORT}'), (v_long, f'обучение на K={K_TEST}'), (v_curr, 'наращивание')]:
    it_, v_ = zip(*vl); ax[1].semilogy(it_, v_, 'o-', ms=3, label=lab)
ax[1].axhline(results['ручное'][K_TEST], c='gray', ls=':', label='ручное (тест)')
ax[1].set(xlabel='итерация Adam', title=fr'контроль на длинной дистанции: валидационный $\Phi$ после {K_TEST} шагов'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")
md(r"""
### Анализ: переобучение на коротком горизонте

**Что выучивается при $K=20$.** Огромный стартовый шаг ($\eta_0\approx5.7$, в 23 раза больше ручного), почти нулевое затухание $\delta$ и такой рост $\gamma$ ($q\approx1.35$), что $\gamma_{\max}$ достигается сразу за горизонтом. На своих 20 шагах это даёт $\Phi\approx6\cdot10^{-3}$ против $31$ у ручного расписания. Но потеря **не видит** шагов после $K$, и параметры, отвечающие за хвост ($\delta$, режим $\gamma=\gamma_{\max}$ при большом шаге), не получают полезного градиента. Задача на 20 шагов «жадная»: выгодно быстро сбросить $\Phi$ большим шагом и не платить за то, что при большом $\gamma$ этот шаг неустойчив.

**Чем это кончается.** Сразу после $k=K$, когда $\gamma\to\gamma_{\max}$, включается механизм этапа 2 (дребезг, ядро гасит лишь часть), и $\Phi$ подскакивает и застревает на уровне $\sim10^{-1}$. На $K=400$ это в 3.5 раза хуже ручного, на $K=3000$ в 35 раз хуже (кривые на свежих стартах). Это **смещение короткого горизонта** в мета-оптимизации (Wu et al., 2018). Тот же эффект дают обе потери ($\mathbb E\log\Phi$ и $\mathbb E\Phi$), так что это свойство горизонта, а не функции потерь.

**Как это выглядит во время обучения** (правый нижний график). Валидационный $\Phi$ после 400 шагов при обучении на $K=20$ — типичная кривая переобучения: первые ~10 итераций Adam он падает в 12 раз (обучение двигает расписание в разумную сторону: чуть больше шаг, быстрее рост $\gamma$), затем растёт и выходит на $\sim0.15$, хотя обучающая потеря продолжает падать.

**Три способа борьбы** (все числа на свежих стартах):

| способ | стоимость обучения | $K=100$ | $K=400$ (цель) | $K=3000$ |
|---|---|---|---|---|
| ручное | — | 3.8 | $4.0\cdot10^{-2}$ | $1.4\cdot10^{-3}$ |
| обучение прямо на $K=400$ | ~60 c | 1.6 | $3.2\cdot10^{-3}$ | $1.4\cdot10^{-3}$ |
| $K=20$ + **контроль на длинной дистанции** (ранний останов по валидационному $\Phi_{400}$) | ~10 c | 0.77 | $3.2\cdot10^{-3}$ | $1.4\cdot10^{-3}$ |
| **наращивание горизонта** $20\to50\to150\to400$ (финальная модель) | ~35 c | $4.1\cdot10^{-2}$ | $1.7\cdot10^{-2}$ | $3.4\cdot10^{-3}$ |

* **Обучение прямо на $K_{\text{test}}$** честно оптимизирует цель и в 12 раз улучшает ручное расписание на $K=400$. Но оно в 20 раз дороже короткого (время и память $\propto K$), градиент через сотни слоёв шумный (на графике валидация сначала ухудшается), и Adam приходится вести малым шагом.
* **Контроль на длинной дистанции** — самый дешёвый и точный способ для заданного $K_{\text{test}}$: короткое обучение плюс выбор чекпойнта по $\Phi$ после 400 шагов на отдельной выборке. Он ловит момент до начала переобучения и даёт тот же результат на цели, что и длинное обучение, в 6 раз дешевле. На хвосте ($K=3000$) развала нет.
* **Наращивание горизонта** даёт качественно другой компромисс. Каждое удлинение развёртки штрафует неустойчивость, выученную на предыдущем этапе, поэтому развала, как у $K=20$, нет: $\Phi$ монотонно убывает до 3000 шагов. Итоговое расписание лучшее на средних горизонтах ($K=50$–$200$: в 30–90 раз лучше ручного). На $K=400$ оно уступает раннему останову в 5 раз, а на хвосте сходится медленнее: последний этап $K=400$ всё ещё «короткий» для режима $\gamma=\gamma_{\max}$, и остаток смещения короткого горизонта виден ($\eta_0\approx1.1$, $\delta$ мало). Если добавить к нему ранний останов по $\Phi_{400}$, выбирается ранний чекпойнт, совпадающий с предыдущим способом. Значит, «лучший» оптимизатор зависит от того, какой горизонт считать целевым, и это нужно фиксировать до обучения.

**Обобщение.** Все числа посчитаны на 128 свежих стартах, которые не участвовали ни в обучении, ни в выборе чекпойнта (обучающие старты новые на каждой итерации, валидация — отдельные 32). Ниже проверен перенос на задачи других размеров.
""")

md(r"""
### Устойчивость к сидам
Мета-потеря негладкая, и одна траектория обучения может оказаться удачной или неудачной. Повторяем обучение с разными сидами: другие обучающие старты (seed $10^4(s+1)+\mathrm{it}$) и другая валидационная выборка. Тестовая выборка та же (128 свежих стартов). Короткий горизонт и ранний останов — 5 сидов (это один прогон обучения), наращивание горизонта — 3 сида (оно дороже).
""")
code(r"""
KS_S = [20, 100, 400, 1000]
agg = {f'обучено K={K_SHORT}': [], f'K={K_SHORT} + ранний останов': [], 'наращивание горизонта': [], 'наращивание + ранний останов': []}
t0 = time.time()
for sd in range(5):
    torch.manual_seed(sd)
    Vs = (P.starts(32, 55555 + 7*sd), K_TEST)
    m1, m1es, _, _ = fit(LearnedOptimizer(P, ker), lambda it: K_SHORT, 150, lr=0.05, val=Vs, every=5, seed0=10_000*(sd + 1), verbose=False)
    agg[f'обучено K={K_SHORT}'].append(evaluate(m1, X_test, KS_S)[0]); agg[f'K={K_SHORT} + ранний останов'].append(evaluate(m1es, X_test, KS_S)[0])
    if sd < 3:
        m2, m2es, _, _ = fit(LearnedOptimizer(P, ker), curr_K, 140, lr=0.03, val=Vs, seed0=10_000*(sd + 1), verbose=False)
        agg['наращивание горизонта'].append(evaluate(m2, X_test, KS_S)[0]); agg['наращивание + ранний останов'].append(evaluate(m2es, X_test, KS_S)[0])
print(f"время: {time.time() - t0:.0f} c\n")
print("метод".ljust(32) + "".join(f"K={K:<24}" for K in KS_S))
print("ручное (без обучения)".ljust(32) + "".join(f"{results['ручное'][K]:<26.2e}" for K in KS_S))
for name, lst in agg.items():
    row = name.ljust(28) + f"({len(lst)}) "
    for K in KS_S:
        v = np.array([d[K] for d in lst]); row += f"{np.exp(np.log(v).mean()):.2e} [{v.min():.1e}..{v.max():.1e}]  "
    print(row)
print("\nв ячейке: геометрическое среднее по сидам [минимум..максимум]")
""")
md(r"""
Выводы:
* **Смещение короткого горизонта — устойчивый эффект**, а не случайность одного прогона. На всех 5 сидах обученное на $K=20$ расписание даёт $\Phi_{20}\approx6\cdot10^{-3}$ (разброс $\pm5\%$) и разваливается на длинной дистанции: $\Phi_{400}\approx0.14$ (диапазон $0.13$–$0.14$), в 3.5 раза хуже ручного.
* **Ранний останов воспроизводим почти без разброса.** На всех сидах $\Phi_{400}=3.2\cdot10^{-3}$, в 12 раз лучше ручного. Причина: лучший чекпойнт всегда находится в первые 5–10 итераций Adam, пока обучение двигает расписание в одну и ту же «разумную» сторону, а различия между сидами накопиться не успевают.
* **Наращивание горизонта чувствительно к сиду**: $\Phi_{400}$ от $1.3\cdot10^{-2}$ до $2.9\cdot10^{-2}$, $\Phi_{100}$ от $1.6\cdot10^{-2}$ до $5.1\cdot10^{-2}$. На каждом сиде оно в десятки раз лучше ручного на средних горизонтах ($K=100$), но на $K=400$ уступает раннему останову. Вывод основного эксперимента подтверждается на всех сидах.
""")

md(r"""
### Обучаемое ядро
До сих пор ядро было фиксированным, а обучались только 4 параметра расписаний. Теперь вместе с ними учатся и параметры ядра $(s_0,s_1,r)$: ядро дифференцируемо (этап 3), и градиент через развёртку доходит до них. Коэрцитивность при этом сохраняется при любых значениях параметров (доказательство не зависит от $s_0,s_1$, а $r=\mathrm{sigmoid}(\cdot)<1$).
""")
code(r"""
torch.manual_seed(0)
lk_short, lk_es, _, v_lk = fit(LearnedOptimizer(P, AttentionKernel(P.n, learn=True)), lambda it: K_SHORT, 150, lr=0.05,
                               val=VAL, every=5, label=f'расписание + ядро, K={K_SHORT}')
lk_curr, lk_curr_es, _, _ = fit(LearnedOptimizer(P, AttentionKernel(P.n, learn=True)), curr_K, 140, lr=0.03,
                                val=VAL, label='расписание + ядро, наращивание')
cmp_models = {f'ядро фикс., K={K_SHORT} + ранний останов': short_es, f'ядро обуч., K={K_SHORT} + ранний останов': lk_es,
              'ядро фикс., наращивание': curr, 'ядро обуч., наращивание': lk_curr,
              f'ядро обуч., K={K_SHORT} (без контроля)': lk_short}
print("\n" + "метод".ljust(40) + "".join(f"K={K:<9}" for K in KS_REPORT[:6]))
for name, m in cmp_models.items():
    r_ = results.get(name) or evaluate(m, X_test, KS_REPORT[:6])[0]
    print(name.ljust(40) + "".join(f"{r_[K]:<11.3e}" for K in KS_REPORT[:6]))
""")
md(r"""
Выводы:
* **Обучаемое ядро + ранний останов — лучший результат во всей работе на целевом горизонте:** $\Phi_{400}=1.5\cdot10^{-3}$ против $3.2\cdot10^{-3}$ с фиксированным ядром (в 2 раза лучше) и $4\cdot10^{-2}$ у ручного (в 26 раз лучше). Это уже почти уровень смещения $\Phi_{\gamma_{\max}}\approx1.37\cdot10^{-3}$, ниже которого при этом $\gamma_{\max}$ опуститься нельзя. Выигрыш виден и на средних горизонтах ($\Phi_{200}$: $3.5\cdot10^{-2}$ против $7.0\cdot10^{-2}$). Лучший чекпойнт — 5-я итерация Adam: параметры ядра сдвинулись умеренно ($s_0$: $0.5\to0.39$, $s_1$: $4\to3.1$, $r$: $0.97\to0.96$), то есть ядро стало чуть уже и чуть меньше подавляет.
* **Больше свободы — сильнее переобучение.** Без контроля обучение уходит туда же, что и раньше, только дальше: ядро сужается ($s_0\to0.12$, $s_1\to1.1$, $r\to0.93$), меньше гасит высокие частоты, и это позволяет ещё более агрессивный шаг ($\eta_0\approx2.1$). На своих 20 шагах хорошо, а на длинной дистанции снова дребезг ($\Phi_{400}\approx0.11$). Наращивание горизонта с обучаемым ядром переобучается сильнее, чем с фиксированным ($\Phi_{400}$: $5.5\cdot10^{-2}$ против $1.7\cdot10^{-2}$): у мета-оптимизатора больше способов «срезать угол». Контроль на длинной дистанции нужен тем сильнее, чем больше обучаемых параметров.
""")

# ---------------- Bonus
md(r"""
## Бонус

### Перенос обученного оптимизатора на другие $(n,M)$
Обученные расписания (не переобучая) применяем к новым задачам другого размера и с другой случайной реализацией $a_m$, $\lambda$. Ядро строится под новое $n$ с теми же $(s_0,s_1,r)$.
""")
code(r"""
def transfer(model, Pn, X, Ks):
    m = LearnedOptimizer(Pn, AttentionKernel(Pn.n))
    m.load_state_dict({k: v for k, v in model.state_dict().items() if k in ('tb', 'tq', 'te', 'td')}, strict=False)
    return evaluate(m, X, Ks)[0]
Ks = [50, 200, 400, 1000]
print("задача".ljust(14) + "метод".ljust(32) + "".join(f"K={K:<9}" for K in Ks))
for (n_, M_, sd) in [(32, 6, 21), (64, 12, 22), (48, 10, 23)]:
    Pn = Problem(n=n_, M=M_, seed=sd); Xn = Pn.starts(64, 4242)
    for name in ['ручное', f'обучено K={K_SHORT}', 'наращивание горизонта', 'наращивание + ранний останов']:
        r_ = transfer(models[name], Pn, Xn, Ks)
        print(f"n={n_}, M={M_}".ljust(14) + name.ljust(32) + "".join(f"{r_[K]:<11.3e}" for K in Ks))
""")
md(r"""
Перенос работает: на всех трёх новых задачах (другие $n$, $M$, $a_m$, $\lambda$) сохраняется та же иерархия, что и на исходной. Расписание с наращиванием лучшее на средних горизонтах, ранний останов лучший на $K=400$ (на $n=64,M=12$ в 3 раза лучше ручного), а к $K=1000$ все разумные расписания выходят на уровень смещения $\Phi_{\gamma_{\max}}$ (на $n=64$ ручное там даже чуть лучше), а короткогоризонтное расписание везде разваливается после $Kpprox20$. Замечание: $\gamma_{\max}=\ln M/\varepsilon$ оставлен от $M=8$; при переносе его стоит пересчитать под новое $M$.

### Логит-параметризация вместо проекции на куб
$x=a+(b-a)\,\sigma(z)$, спуск по $z$ без проекции. Граница куба недостижима, и clamp (у которого нулевая производная на гранях, что плохо для обратного прохода через развёртку) не нужен. Цена — сжатие градиента $\sigma'(z)$ у границ и искажение геометрии (ядро работает в $z$-координатах).
""")
code(r"""
def run_logit(Pr, X, gam_fn, eta_fn, K, kernel=None):
    lo, hi = Pr.lo, Pr.hi
    z = torch.logit(((X - lo)/(hi - lo)).clamp(1e-6, 1 - 1e-6)); out = []
    for k in range(K):
        z = z.detach().requires_grad_(True)
        x = lo + (hi - lo)*torch.sigmoid(z)
        g, = torch.autograd.grad(Pr.Phig(x, gam_fn(k)).sum(), z)
        z = z - eta_fn(k)*(g if kernel is None else kernel(g))
        out.append(Pr.Phi((lo + (hi - lo)*torch.sigmoid(z)).detach()).mean().item())
    return out
def run_logit_x(Pr, X, gam_fn, eta_fn, K, kernel):
    # ядро применяется к градиенту по x, шаг переносится в z делением на якобиан dx/dz
    lo, hi = Pr.lo, Pr.hi
    z = torch.logit(((X - lo)/(hi - lo)).clamp(1e-6, 1 - 1e-6)); out = []
    for k in range(K):
        s_ = torch.sigmoid(z); x = (lo + (hi - lo)*s_).requires_grad_(True)
        g, = torch.autograd.grad(Pr.Phig(x, gam_fn(k)).sum(), x)
        J = (hi - lo)*s_*(1 - s_)
        z = (z - eta_fn(k)*kernel(g)/J.clamp_min(1e-12)).clamp(-12, 12).detach()
        out.append(Pr.Phi(lo + (hi - lo)*torch.sigmoid(z)))
    return out
gh = lambda k: min(GMAX, 1.05**k); et = lambda k: 1/P.L0
X = X_test[:32]
_, Hproj = run(katt, X, gh, et, 1000, record=True)
proj_all = [P.Phi(x) for x in Hproj['x']]
z_plain = run_logit(P, X, gh, et, 1000)                       # без ядра, спуск по z
z_kern = run_logit(P, X, gh, et, 1000, kernel=ker)            # ядро в z-координатах
x_kern = run_logit_x(P, X, gh, et, 1000, ker)                 # ядро в x, шаг в z
plt.figure(figsize=(7, 3.6))
plt.semilogy([p.median().item() for p in proj_all], label='проекция + ядро (медиана)')
plt.semilogy([p.median().item() for p in x_kern], '--', label='логит, ядро по x (медиана)')
plt.semilogy([p.mean().item() for p in x_kern], ':', label='логит, ядро по x (среднее)')
plt.semilogy(z_kern, label='логит, ядро по z (среднее)'); plt.semilogy(z_plain, label='логит, без ядра (среднее)')
plt.title(r'ручное $\gamma_k$, $\eta=1/L_0$'); plt.xlabel('k'); plt.legend(fontsize=7); plt.tight_layout(); plt.show()
print(f"после 1000 шагов: проекция+ядро  среднее {proj_all[-1].mean():.3e}, медиана {proj_all[-1].median():.3e}")
print(f"                  логит, ядро по x среднее {x_kern[-1].mean():.3e}, медиана {x_kern[-1].median():.3e}, "
      f"застрявших (Phi>0.01): {(x_kern[-1] > 0.01).sum().item()}/{len(X)}")
print(f"                  логит, ядро по z среднее {z_kern[-1]:.3e};  логит без ядра среднее {z_plain[-1]:.3e}")
""")
md(r"""
### Многоголовый фильтр с разными температурами
Вместо одной головы с адаптивной шириной — $H=3$ головы с **фиксированными** ширинами $\sigma_h\in\{0.5,\,1.5,\,4.5\}$ (разные «температуры» позиционного внимания) и вентиль над головами, тоже softmax:
$$
\pi(g)=\operatorname{softmax}\big(\alpha+\beta\,h(g)\big),\qquad
W_\omega=(1-r)+r\sum_{h}\pi_h(g)\,|\hat\beta^{(h)}_\omega|^2 .
$$
Это прямая аналогия многоголового внимания: каждая голова смотрит на свой масштаб соседства, а вентиль решает, каким головам доверять (как mixture-of-experts над головами). Коэрцитивность сохраняется: $W_\omega$ — выпуклая комбинация чисел из $[1-r,1]$, поэтому $(1-r)\|g\|^2\le\langle d,g\rangle\le\|g\|^2$ с тем же доказательством. Стоимость та же: $|\hat\beta^{(h)}|^2$ считаются один раз, на шаге — два БПФ и $O(Hn)$.
""")
code(r"""
class MultiHeadKernel(torch.nn.Module):
    def __init__(self, n, sigmas=(0.5, 1.5, 4.5), r=0.97, learn=False):
        super().__init__()
        k = torch.arange(n); rho2 = torch.minimum(k, n - k).double()**2
        B2 = torch.stack([torch.fft.rfft(torch.softmax(-rho2/(2*s**2), -1)).abs()**2 for s in sigmas])
        self.register_buffer('B2', B2)                                   # (H, n/2+1): отклики голов
        self.register_buffer('lam', (4*torch.sin(math.pi*k/n)**2)[:n//2 + 1])
        self.n, self.sigmas = n, sigmas
        H = len(sigmas)
        mk = (lambda v: torch.nn.Parameter(v)) if learn else (lambda v: v)
        self.alpha = mk(torch.zeros(H))
        self.beta = mk(torch.linspace(-8., 8., H))                         # рваный g -> широкая голова
        self.lr = mk(torch.tensor(math.log(r/(1 - r))))
    def mix(self, g):
        G = torch.fft.rfft(g); E = G.abs()**2
        h = (self.lam*E).sum(-1)/(4*E.sum(-1) + 1e-300)
        return G, torch.softmax(self.alpha + self.beta*h[..., None], -1), h
    def forward(self, g):
        G, pi, _ = self.mix(g); r = torch.sigmoid(self.lr)
        return torch.fft.irfft(((1 - r) + r*(pi @ self.B2))*G, self.n)
    def describe(self):
        if not isinstance(self.alpha, torch.nn.Parameter): return {}
        return dict(alpha=[round(v, 2) for v in self.alpha.tolist()], beta=[round(v, 2) for v in self.beta.tolist()],
                    r=torch.sigmoid(self.lr).item())

mh = MultiHeadKernel(P.n)
for name, g in tests.items():
    ratio = (mh(g)*g).sum(-1)/(g*g).sum(-1)
    print(f"коэрцитивность, {name:14s}: <d,g>/||g||^2 в [{ratio.min().item():.4f}, {ratio.max().item():.4f}]")
print("gradcheck:", torch.autograd.gradcheck(lambda g: MultiHeadKernel(P.n, learn=True)(g), (gtest,)))
eta_mh, _ = tune(mh); r_mh = score(mh, eta_mh, X_chk)
print("\nчестное сравнение (шаг подобран отдельно, как в этапе 3):")
for name in ['адаптивное ядро (s0=0.5, s1=4, r=0.97)', 'фикс. ширина sigma=1.5']:
    e_, r_ = TUNED[name]; print(f"{name:42s} eta={e_:.3f}  Phi_200={r_[200]:.3e}  Phi_500={r_[500]:.3e}")
print(f"{'многоголовое (3 головы, фикс. вентиль)':42s} eta={eta_mh:.3f}  Phi_200={r_mh[200]:.3e}  Phi_500={r_mh[500]:.3e}")
torch.manual_seed(0)
mh_short, mh_es, _, _ = fit(LearnedOptimizer(P, MultiHeadKernel(P.n, learn=True)), lambda it: K_SHORT, 150, lr=0.05,
                            val=VAL, every=5, label=f'расписание + многоголовое ядро, K={K_SHORT}')
r_mhes = evaluate(mh_es, X_test, KS_REPORT[:6])[0]
print("\n" + "метод".ljust(46) + "".join(f"K={K:<9}" for K in KS_REPORT[:6]))
for name, r_ in [(f'одна голова (фикс.), K={K_SHORT} + ранний останов', results[f'K={K_SHORT} + ранний останов по Φ_{K_TEST}']),
                 (f'многоголовое (обуч.), K={K_SHORT} + ранний останов', r_mhes)]:
    print(name.ljust(46) + "".join(f"{r_[K]:<11.3e}" for K in KS_REPORT[:6]))
hh = torch.linspace(0, 1, 101)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
for j, (m_, ttl) in enumerate([(mh, 'вентиль голов до обучения'), (mh_es.layer.kernel, 'после обучения (лучший чекпойнт)')]):
    pi = torch.softmax(m_.alpha.detach() + m_.beta.detach()*hh[:, None], -1)
    for hd in range(3): ax[j].plot(hh, pi[:, hd], label=fr'голова $\sigma={m_.sigmas[hd]}$')
    ax[j].set(xlabel=r'шероховатость $h(g)$', ylabel=r'$\pi_h$', title=ttl); ax[j].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")
md(r"""
Выводы:
* Коэрцитивность и дифференцируемость проверены численно (`gradcheck`, отношение $\langle d,g\rangle/\|g\|^2\ge1-r=0.03$).
* **Многоголовый фильтр сдвигает компромисс в сторону скорости.** С подобранным шагом он лучший из всех ядер на коротком горизонте ($\Phi_{200}=5.3\cdot10^{-2}$ против $0.25$ у одноголового), потому что допускает вдвое больший шаг ($0.44$). Но на $K=500$ уступает ($5.2\cdot10^{-3}$ против $2.2\cdot10^{-3}$). Широкая голова ($\sigma=4.5$) в рваном режиме срезает больше полезных частот, чем непрерывно подстраиваемая ширина.
* С обучаемым вентилем голов и ранним остановом картина та же: заметно лучше одной головы на $K=100$–$200$ ($0.23$ и $0.037$ против $0.77$ и $0.070$), но хуже на целевом $K=400$ ($5.4\cdot10^{-3}$ против $3.2\cdot10^{-3}$). На $K=1000$ все выходят на уровень смещения.
* По графику вентиля видно, чему научилось обучение: средняя голова ($\sigma=1.5$) забирает область умеренно рваных градиентов ($h\approx0.05$–$0.25$), а при гладком градиенте узкие головы получают больше веса, чем широкая. То есть сглаживание стало плавнее зависеть от шероховатости, ближе к непрерывной адаптивной ширине одноголового ядра.
* Итог: многоголовость дала **другой**, а не строго лучший оптимизатор. Если важна скорость на первых сотнях шагов, лучше многоголовое ядро. Если нужна точность к $K=400$, лучше одна адаптивная голова, особенно обучаемая (раздел выше).
""")

md(r"""
## Ограничения
* **Один класс тестовых задач.** Квадратичная $f_0$ с циклической разностью и линейные ветви. Свёрточное ядро обосновано именно трансляционной инвариантностью этой задачи. На задаче без циклической структуры свёртка не является естественным предобуславливателем, и бонус с логит-параметризацией показывает, как ядро ломается, когда инвариантность нарушена.
* **Оптимум строго внутри куба.** Проекция почти не работает на финальной стадии. Задачи, где в оптимуме активны грани куба, не проверялись.
* **Малые размеры** ($n\le64$, $M\le12$) и CPU. Выигрыш БПФ по времени показан отдельным замером, а не в самих экспериментах.
* **Мета-обучение.** Всего 4–7 обучаемых параметров, негладкая мета-потеря, лог-потеря вместо арифметического среднего (обоснование в этапе 4). Результаты наращивания горизонта зависят от сида (раздел про сиды). «Лучший» метод зависит от выбранного целевого горизонта $K_{\text{test}}$.
* **Перенос** проверен без пересчёта $\gamma_{\max}$ под новое $M$.
* **Константы ядра** ($s_0,s_1,r$) выбраны вручную в этапе 3. Обучение показывает, что они близки к хорошим, но не оптимальны.
""")

md(r"""
Результат бонуса поучительный.

* **Ядро в $z$-координатах не работает.** Якобиан $J_i=(b-a)\sigma'(z_i)$ у случайного старта свой у каждой координаты, поэтому $g_z=J\odot g_x$ — гладкий градиент, умноженный на покоординатный шум. Это уже «белый» вектор: ядро считает его рваным и почти весь гасит ($W\approx1-r$). Логит-замена ломает трансляционную инвариантность, на которой держится свёртка (этап 3).
* **Правильная комбинация** — внимание по $x$ (там есть циклическая структура) и перенос шага в $z$ делением на $J$. Для типичных стартов это совпадает с проекцией (медианы равны), но несколько стартов, у которых координаты начинались вплотную к граням, застревают в насыщении сигмоиды ($\sigma'\to0$). Это известная цена барьерной параметризации.
* Вывод: для этой задачи (оптимум строго внутри куба) проекция проще и надёжнее. Плюс логит-версии в гладкости развёртки (у clamp нулевая производная на гранях), что важно только при обучении через `create_graph`.

## 6. Ответы на вопросы этапов (кратко)

1. **Мягкий и жёсткий вентиль.** $\arg\max$ даёт разрывное поле направлений, и у ребра метод прыгает через него (дребезг с амплитудой $\sim\eta\|a_m-a_l\|$). Softmax даёт непрерывную выпуклую комбинацию градиентов почти активных ветвей ($\varepsilon$-субградиент) и скольжение вдоль ребра. Цена — смещение $\le\ln M/\gamma$ и кривизна $\sim\gamma$ поперёк ребра.
2. **Неудача при большом $\gamma$.** Кривизна $\nabla^2\Phi_\gamma$ растёт $\propto\gamma$ вдоль направлений $a_m-a_l$, а это зигзаг, то есть частота Найквиста. Отсюда пик спектра $\nabla\Phi_\gamma$ на $\omega=n/2$ и смена знака каждый шаг. Точная формула $\nabla^2\Phi_\gamma(x^*)=H_0+\gamma C$ совпадает с численным гессианом; при $\gamma_{\max}$ обусловленность $\approx10^4$. Уменьшение скалярного шага лечит устойчивость ценой замедления всех гладких мод: обусловленность $\sim\gamma\lambda_{\max}(C)/\mu\sim1/\varepsilon$. Нужен частотно-зависимый шаг.
3. **Ядро.** $d=\mathcal F^{-1}\big[((1-r)+r|\hat\beta(g)|^2)\,\hat g\big]$, где $\beta$ — softmax-внимание по относительным сдвигам с температурой от шероховатости $g$. Оно дифференцируемо, $(1-r)\|g\|^2\le\langle d,g\rangle\le\|g\|^2$ (Парсеваль + $|\hat\beta|\le1$), стоит $O(n\log n)$. Это самовнимание с позиционными запросами/ключами и значениями $g$: трансляционно-инвариантное, поэтому свёртка. Оно гасит дребезг и позволяет большой шаг: при честно подобранном шаге для каждого метода оно в 25 раз точнее градиента. Адаптивная ширина лучше лучшей фиксированной примерно в 1.5 раза; многоголовый вариант быстрее на коротких горизонтах, но менее точен.
4. **Обученный оптимизатор.** Короткий горизонт выучивает жадно-агрессивный шаг, который ломается сразу после $K$ (смещение короткого горизонта; валидация на длинной дистанции показывает классическую U-кривую переобучения). Обучение прямо на длинном горизонте честно, но дорого. Контроль на длинной дистанции (ранний останов) даёт тот же результат на целевом $K=400$ — в 12 раз лучше ручного — в 6 раз дешевле. Наращивание горизонта убирает развал и лучше всего на средних горизонтах, но на хвосте сохраняет остаток смещения. Если вместе с расписанием обучать параметры ядра, ранний останов даёт лучший результат работы ($\Phi_{400}=1.5\cdot10^{-3}$, в 26 раз лучше ручного), а без контроля переобучение сильнее: чем больше свободы, тем нужнее контроль на длинной дистанции. Выводы устойчивы к сидам (5 повторов) и проверены на свежих стартах и при переносе на другие $(n,M)$.
""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'lse_maximin_attention.ipynb')
print("cells:", len(cells))
