# =============================================================================
#   LATENCY BLOCK (Section 2.3)
#   Individual ex-Gaussian fits to the correct responses, goodness of fit, check of the
#   commission-error latencies, and representation of each child's RT distribution by
#       lambda_i = (log M_i, log D_i, omega_i),
#   M = mu + tau (mean), D = sqrt(sigma^2 + tau^2) (standard deviation), omega = sigma / D,
#   with the covariance matrix S_i of its estimation error.
#
#   Response coding (DMDX): rt > 0 correct response; rt < 0 commission error with
#   latency |rt|; rt = -2500 omission (no response within the 2500 ms window).
#
#   - The ex-Gaussian model, truncated to [0, 2500], is fitted by maximum likelihood to
#     the correct responses (the optimisation is carried out on (log mu, log sigma, log tau)).
#   - Goodness of fit per child: Anderson-Darling test with p-values from a parametric
#     bootstrap in which the model is refitted to every simulated sample
#     (scipy.stats.goodness_of_fit); Benjamini-Hochberg across children.
#   - Commission errors: probability integral transform under each child's model, median
#     per child, one-sided Wilcoxon signed-rank test against 1/2.
#   - lambda_i is obtained by transforming the estimates of (mu_i, sigma_i, tau_i).
#   - S_i: robust (Minimum Covariance Determinant) covariance of the bootstrap refits of
#     that same parametric bootstrap, each transformed to lambda.
# =============================================================================

# =============================================================================
#                              DATA ROUTE
# =============================================================================
path = r'C:\Users\gonza\Documents\rt_analysis\datos_limpios.csv'

# =============================================================================
#                              PARAMETERS
# =============================================================================
N_TRIALS = 166
RT_MAX = 2500.0
OMISSION_CODE = -2500
N_BOOT_AD = 5_000
N_JOBS = -1
SEED = 123

# =============================================================================
#                              LIBRARIES
# =============================================================================
import sys
import warnings
import numpy as np
import pandas as pd
import scipy
import scipy.stats as st
import scipy.optimize as opt
import joblib
from joblib import Parallel, delayed
import sklearn
from sklearn.covariance import MinCovDet
import matplotlib
import matplotlib.pyplot as plt

print("Software versions:")
print(f"  Python {sys.version.split()[0]} | numpy {np.__version__} | pandas {pd.__version__} | "
      f"scipy {scipy.__version__} | joblib {joblib.__version__} | "
      f"scikit-learn {sklearn.__version__} | matplotlib {matplotlib.__version__}")

# =============================================================================
#                              PLOT STYLE
# =============================================================================
plt.rcParams.update({
    'text.usetex': False,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 10,
    'axes.linewidth': 1.5,
    'xtick.major.width': 1.5,
    'ytick.major.width': 1.5,
    'lines.linewidth': 2.0,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'figure.autolayout': True,
    'pdf.fonttype': 42,
    'savefig.bbox': 'tight',
})
COLORS = ['#E06666', '#4A90E2', '#5B8C5A', '#222222', '#D9D9D9', '#CC3311']
rng = np.random.default_rng(SEED)

# =============================================================================
#                         DATA LOADING & RESPONSE CODING
# =============================================================================
df = pd.read_csv(path, index_col='id')
df['type'] = np.select([df['rt'] > 0, df['rt'] == OMISSION_CODE],
                       ['correct', 'omission'], default='commission')
df['latency'] = np.where(df['type'] == 'omission', np.nan, df['rt'].abs())

counts = (df.groupby('id')['type'].value_counts().unstack(fill_value=0)
            .reindex(columns=['correct', 'commission', 'omission'], fill_value=0))
counts['errors'] = counts['commission'] + counts['omission']
ids = counts.index
N = len(ids)

print(f"\nChildren: {N}  |  trials: {len(df)}")
print(f"  Correct: {counts['correct'].sum()}  |  commission errors: {counts['commission'].sum()}  |  "
      f"omissions: {counts['omission'].sum()}")


# =============================================================================
#   TRUNCATED EX-GAUSSIAN
#   A scipy.stats.rv_continuous distribution on [0, RT_MAX] with shapes (mu, sigma, tau),
#   built on scipy.stats.exponnorm (shape K = tau / sigma, loc = mu, scale = sigma).
#   The methods below the density and distribution function are needed by the
#   bootstrap of scipy.stats.goodness_of_fit:
#   - _rvs: simulation as Normal(mu, sigma) + Exponential(tau), rejecting values
#     outside the window;
#   - _sf, _logcdf, _logsf: explicit expressions used by the Anderson-Darling statistic
#     (the generic versions invert the distribution function at every call);
#   - fit: maximum likelihood on the scale (log mu, log sigma, log tau), with loc = 0
#     and scale = 1 fixed, starting from the given values if provided.
# =============================================================================
def nll_log(theta, t):
    mu, s, tau = np.exp(theta)
    K = tau / s
    with np.errstate(all='ignore'):
        Z = st.exponnorm.cdf(RT_MAX, K, loc=mu, scale=s) - st.exponnorm.cdf(0.0, K, loc=mu, scale=s)
        val = -(np.sum(st.exponnorm.logpdf(t, K, loc=mu, scale=s)) - len(t) * np.log(Z))
    return val if np.isfinite(val) else 1e12


class TruncExGauss(st.rv_continuous):
    def _argcheck(self, mu, sigma, tau):
        return (mu > 0) & (sigma > 0) & (tau > 0)

    def _norm(self, mu, sigma, tau):
        K = tau / sigma
        F0 = st.exponnorm.cdf(0.0, K, loc=mu, scale=sigma)
        return K, F0, st.exponnorm.cdf(RT_MAX, K, loc=mu, scale=sigma) - F0

    def _logpdf(self, x, mu, sigma, tau):
        K, _, Z = self._norm(mu, sigma, tau)
        return st.exponnorm.logpdf(x, K, loc=mu, scale=sigma) - np.log(Z)

    def _pdf(self, x, mu, sigma, tau):
        return np.exp(self._logpdf(x, mu, sigma, tau))

    def _cdf(self, x, mu, sigma, tau):
        K, F0, Z = self._norm(mu, sigma, tau)
        return np.clip((st.exponnorm.cdf(x, K, loc=mu, scale=sigma) - F0) / Z, 0.0, 1.0)

    def _sf(self, x, mu, sigma, tau):
        K, F0, Z = self._norm(mu, sigma, tau)
        return np.clip((F0 + Z - st.exponnorm.cdf(x, K, loc=mu, scale=sigma)) / Z, 0.0, 1.0)

    def _logcdf(self, x, mu, sigma, tau):
        return np.log(self._cdf(x, mu, sigma, tau))

    def _logsf(self, x, mu, sigma, tau):
        return np.log(self._sf(x, mu, sigma, tau))

    def _rvs(self, mu, sigma, tau, size=None, random_state=None):
        mu, sigma, tau = (np.broadcast_to(p, size) for p in (mu, sigma, tau))
        out = random_state.normal(mu, sigma) + random_state.exponential(tau)
        bad = (out < 0) | (out > RT_MAX)
        while bad.any():
            out[bad] = random_state.normal(mu[bad], sigma[bad]) + random_state.exponential(tau[bad])
            bad = (out < 0) | (out > RT_MAX)
        return out

    def fit(self, data, *guess, **kwds):
        data = np.asarray(data, dtype=float)
        if len(guess) == 3:
            th0 = np.log(guess)
            opts = dict(xatol=1e-5, fatol=1e-6, maxiter=5000)
        else:
            K0, loc0, sc0 = st.exponnorm.fit(data)
            th0 = np.log([max(loc0, 50.0), sc0, max(K0 * sc0, 1.0)])
            opts = dict(xatol=1e-8, fatol=1e-10, maxiter=20000)
        res = opt.minimize(nll_log, th0, args=(data,), method='Nelder-Mead', options=opts)
        mu, sigma, tau = np.exp(res.x)
        self._last_success = res.success
        if len(guess) == 3 and getattr(self, '_record', None) is not None:
            self._record.append((res.x.copy(), res.success))
        return mu, sigma, tau, 0.0, 1.0


trunc_exgauss = TruncExGauss(a=0.0, b=RT_MAX, name='trunc_exgauss', shapes='mu, sigma, tau')


def to_lambda(th):
    mu, sigma, tau = np.exp(th[..., 0]), np.exp(th[..., 1]), np.exp(th[..., 2])
    M, D = mu + tau, np.sqrt(sigma ** 2 + tau ** 2)
    return np.stack([np.log(M), np.log(D), sigma / D], axis=-1)


def process_child(t, seed):
    warnings.filterwarnings('ignore')
    mu, sigma, tau, _, _ = trunc_exgauss.fit(t)
    conv = trunc_exgauss._last_success
    th = np.log([mu, sigma, tau])

    trunc_exgauss._record = []
    gof = st.goodness_of_fit(trunc_exgauss, t, statistic='ad',
                             known_params={'loc': 0.0, 'scale': 1.0},
                             fit_params={'mu': mu, 'sigma': sigma, 'tau': tau},
                             n_mc_samples=N_BOOT_AD, rng=np.random.default_rng(seed))
    record, trunc_exgauss._record = trunc_exgauss._record, None

    assert len(record) == N_BOOT_AD + 1
    boot = np.array([x for x, ok in record[1:] if ok])
    mcd = MinCovDet(random_state=seed).fit(to_lambda(boot))
    S = mcd.covariance_
    pos_def = bool(np.all(np.linalg.eigvalsh(S) > 0))
    out_frac = 1 - mcd.support_.mean()
    return th, S, conv, pos_def, len(boot), out_frac, boot, gof.statistic, gof.pvalue


def correct_latencies(i):
    return df.loc[[i]].query("type == 'correct'")['latency'].values


def cdf_child(x, th):
    return trunc_exgauss.cdf(x, *np.exp(th))


# =============================================================================
#   1. INDIVIDUAL FITS TO CORRECT RESPONSES AND GOODNESS OF FIT
# =============================================================================
print(f"\n>>> 1. Truncated ex-Gaussian fits, parametric bootstrap goodness of fit and "
      f"error covariance (B = {N_BOOT_AD} per child)")
results = Parallel(n_jobs=N_JOBS, verbose=5)(
    delayed(process_child)(correct_latencies(i), SEED + j) for j, i in enumerate(ids))

theta, Smat, rows = {}, {}, []
boot_refits = {}
for i, (th, S, conv, pd_ok, n_ok, out_frac, boot, A2, p) in zip(ids, results):
    theta[i], Smat[i], boot_refits[str(i)] = th, S, boot
    rows.append(dict(id=i, n_correct=len(correct_latencies(i)), converged=conv,
                     S_pd=pd_ok, boot_converged=n_ok, boot_outlying=out_frac, AD=A2, AD_p=p,
                     **{f'SE_{nm}': np.sqrt(S[j, j]) for j, nm in
                        enumerate(['log_M', 'log_D', 'omega'])}))
fitinfo = pd.DataFrame(rows).set_index('id')
fitinfo['AD_p_fdr'] = st.false_discovery_control(fitinfo['AD_p'], method='bh')
print(f"  Optimiser converged: {fitinfo['converged'].sum()} / {N}  |  "
      f"positive-definite S_i: {fitinfo['S_pd'].sum()} / {N}  |  "
      f"converged bootstrap refits per child: min {fitinfo['boot_converged'].min()} / {N_BOOT_AD}")
print(f"  Proportion of outlying bootstrap refits (MCD) per child: median "
      f"{fitinfo['boot_outlying'].median():.3f}, max {fitinfo['boot_outlying'].max():.3f}")
print(f"  Correct responses per child: min {fitinfo['n_correct'].min()}, "
      f"median {fitinfo['n_correct'].median():.0f}")
print(f"  Anderson-Darling: median A2 = {fitinfo['AD'].median():.3f}, "
      f"children with p < 0.05: {(fitinfo['AD_p'] < 0.05).sum()}, "
      f"after FDR: {(fitinfo['AD_p_fdr'] < 0.05).sum()}")
print("  Children with FDR-adjusted p < 0.05:")
print(fitinfo[fitinfo['AD_p_fdr'] < 0.05][['n_correct', 'AD', 'AD_p', 'AD_p_fdr']].round(4).to_string())

# =============================================================================
#   2. COMMISSION-ERROR LATENCIES UNDER EACH CHILD'S MODEL
#   For every commission error, u = F_i(|rt|) with the child's model fitted to correct
#   responses only. To preserve independence across observations, each child with
#   commission errors is summarised by their median PIT (median_u) and tested against
#   the null median of 0.5 via a one-sided Wilcoxon signed-rank test.
# =============================================================================
print("\n>>> 2. Commission-error latencies")
comm = df[df['type'] == 'commission'].copy()
comm['u'] = [float(cdf_child(lat, theta[i])) for i, lat in zip(comm.index, comm['latency'])]

child_u = comm.groupby(level=0)['u'].agg(
    n_comm='count',
    median_u='median',
    prop_lt_05=lambda x: (x < 0.05).mean(),
    prop_lt_50=lambda x: (x < 0.50).mean()
)
w_res = st.wilcoxon(child_u['median_u'] - 0.5, alternative='less')

print(f"  Commission errors: {len(comm)} from {len(child_u)} children")
print(f"  Child-level PIT summary (N = {len(child_u)} independent children):")
print(f"    median of child medians u = {child_u['median_u'].median():.3f} "
      f"(IQR: {child_u['median_u'].quantile(0.25):.3f}–{child_u['median_u'].quantile(0.75):.3f})")
print(f"    mean proportion per child with u < 0.05 = {child_u['prop_lt_05'].mean():.3f}, "
      f"with u < 0.50 = {child_u['prop_lt_50'].mean():.3f}")
print(f"    One-sample Wilcoxon test (H0: median_u = 0.5, one-sided): "
      f"W = {w_res.statistic:.1f}, p = {w_res.pvalue:.3g}")

u_correct = np.concatenate([cdf_child(correct_latencies(i), theta[i]) for i in ids])
w_correct = np.concatenate([np.full(len(correct_latencies(i)), 1.0 / len(correct_latencies(i)))
                            for i in ids])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))

ax1.hist(u_correct, bins=20, range=(0, 1), weights=w_correct, density=True,
         color=COLORS[4], edgecolor=COLORS[3])
ax1.axhline(1, color=COLORS[3], ls='--', lw=1.2)
ax1.set_xlabel('PIT of correct responses')
ax1.set_ylabel('Density')

ax2.hist(child_u['median_u'], bins=20, range=(0, 1), density=True,
         color=COLORS[4], edgecolor=COLORS[3])
ax2.axvline(0.5, color=COLORS[3], ls='--', lw=1.2, label='Null median (0.5)')
ax2.axvline(child_u['median_u'].median(), color=COLORS[0], ls='-', lw=2.0,
            label=f"Observed median ({child_u['median_u'].median():.2f})")
ax2.set_xlabel("Child's median PIT of commission errors")
ax2.set_ylabel('Density')
ax2.legend()

plt.savefig("Figure5.pdf", format="pdf", bbox_inches="tight")
plt.show()

# =============================================================================
#   3. REPRESENTATION lambda_i = (log M_i, log D_i, omega_i)
# =============================================================================
print("\n>>> 3. Representation lambda = (log M, log D, omega)")
good = fitinfo.index[fitinfo['S_pd']]
LAM = np.array([to_lambda(theta[i]) for i in good])
SS = np.array([Smat[i] for i in good])
names = ['log_M', 'log_D', 'omega']
for j, nm in enumerate(names):
    print(f"  {nm}: mean = {LAM[:, j].mean():.3f}, SD between children = {LAM[:, j].std(ddof=1):.3f}, "
          f"median estimation SE = {np.median(np.sqrt(SS[:, j, j])):.3f}")

fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for j, (ax, lab) in enumerate(zip(axs, [r'$\log M$', r'$\log D$', r'$\omega$'])):
    ax.hist(LAM[:, j], bins=20, color=COLORS[4], edgecolor=COLORS[3])
    ax.set_xlabel(lab)
    ax.set_ylabel('Number of children')
plt.savefig("Figure6.pdf", format="pdf", bbox_inches="tight")
plt.show()

# =============================================================================
#   4. REPRESENTATION FOR THE JOINT MODEL
#   lambda_i, entries of S_i and number of errors k_i (commission errors plus omissions).
# =============================================================================
print("\n>>> 4. Representation for the joint model")
out = pd.DataFrame(LAM, index=good, columns=names)
for a in range(3):
    for b in range(a, 3):
        out[f'S_{names[a]}_{names[b]}'] = SS[:, a, b]
out['errors'] = counts.loc[good, 'errors'].values
out.index.name = 'id'
print(f"  Children in the representation: {len(out)} / {N}")

out.to_csv('representation.csv')
fitinfo.to_csv('latency_fit.csv')
np.savez_compressed('bootstrap_refits.npz', **boot_refits)
print("\n  Saved: representation.csv (lambda, entries of S_i, errors), "
      "latency_fit.csv (fit diagnostics) and bootstrap_refits.npz "
      "(bootstrap refits of (log mu, log sigma, log tau) per child)")