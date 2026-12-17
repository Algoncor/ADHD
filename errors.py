# =============================================================================
#   ERROR BLOCK
#   Implements the error analysis subsection of Materials and methods.
#     - Independence within participants: Wald-Wolfowitz runs test;
#     - Homogeneity across trials: Cochran's Q and sensitivity analysis
#       excluding the first N_INITIAL trials;
#     - logit-normal-Binomial model for the number of errors per participant,
#           k_i | p_i ~ Binomial(n, p_i),   logit(p_i) ~ Normal(m, s^2),
#       fitted by maximum likelihood (Gauss-Hermite quadrature).
#       Goodness of fit assesed with the chi-squared statistic via parametric
#       bootstrap p-value.
#     - Participants incompatible with the fitted model: one-sided p-value
#           p_i = P(K >= k_i)
#       under the model fitted without participant i (leave-one-out), with
#       Benjamini-Hochberg, and a sensitivity fit excluding them.
# =============================================================================

# =============================================================================
#                              DATA ROUTE
# =============================================================================
path = r'C:\Users\gonza\Documents\rt_analysis\datos_limpios.csv'

# =============================================================================
#                              PARAMETERS
# =============================================================================
N_TRIALS = 166
N_PERM = 10_000           # permutations per participant (runs test)
N_BOOT = 10_000           # parametric bootstrap replicates
N_INITIAL = 15            # initial trials excluded in the sensitivity analysis
MIN_EXPECTED = 1.0        # minimum expected frequency per class (chi-squared)
N_GH = 100                 # Gauss-Hermite nodes
SEED = 123

# =============================================================================
#                              LIBRARIES
# =============================================================================
import os
import sys
import numpy as np
import pandas as pd
import scipy
import scipy.stats as st
import scipy.optimize as opt
from scipy.special import expit, logsumexp
from numpy.polynomial.hermite import hermgauss
import statsmodels
from statsmodels.stats.contingency_tables import cochrans_q
import matplotlib
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(path))

print("Software versions:")
print(f"  Python {sys.version.split()[0]} | numpy {np.__version__} | pandas {pd.__version__} | "
      f"scipy {scipy.__version__} | statsmodels {statsmodels.__version__} | "
      f"matplotlib {matplotlib.__version__}")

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
#                         DATA LOADING & PREPROCESSING
# =============================================================================
df = pd.read_csv(path, index_col='id')
df['is_error'] = df['rt'] < 0
df['stimulus'] = df.groupby('id').cumcount()

# Participants x trials matrix, 1 = error, 0 = correct
E = (df.reset_index()
       .pivot(index='id', columns='stimulus', values='is_error')
       .astype(float))
k = E.sum(axis=1).astype(int).values
n = N_TRIALS
N = len(k)
print(f"\nParticipants: {N}  |  trials per participant: {n}")

# =============================================================================
#   0. NUMBER OF ERRORS
# =============================================================================
print("\n>>> 0. Number of errors")
desc = st.describe(k)
print(f"  mean = {desc.mean:.3f}, SD = {np.sqrt(desc.variance):.3f}, min = {desc.minmax[0]}, "
      f"max = {desc.minmax[1]}, participants with 0 errors = {(k == 0).sum()}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
ax1.bar(np.arange(k.max() + 1), np.bincount(k), color=COLORS[4], edgecolor=COLORS[3], lw=0.5)
ax1.set_xlabel('Number of errors')
ax1.set_ylabel('Number of children')
ax2.boxplot(k, vert=False, patch_artist=True,
            boxprops=dict(facecolor=COLORS[4], color=COLORS[3]),
            medianprops=dict(color=COLORS[0], linewidth=2),
            flierprops=dict(marker='o', markerfacecolor='none', markeredgecolor=COLORS[3]))
ax2.set_xlabel('Number of errors')
ax2.set_yticks([])
plt.savefig("Figure1.pdf", format="pdf", bbox_inches="tight")
plt.show()

# =============================================================================
#   1. INDEPENDENCE WITHIN PARTICIPANTS: WALD-WOLFOWITZ RUNS TEST
#   Statistic: number of runs R_i. Null distribution: exact distribution of R_i
#   conditional on k_i, obtained by permuting the participant's own sequence
#   (scipy.stats.permutation_test, permutation_type='pairings', which permutes
#   the order of a single sample). One-sided: clustering produces few runs.
#   Participants with fewer than two errors are not tested.
# =============================================================================
print("\n>>> 1. Runs test")


def n_runs(x, axis):
    """Number of runs along `axis`."""
    return 1 + np.sum(np.diff(x, axis=axis) != 0, axis=axis)

rows = []
for idx, row in E.iterrows():
    x = row.dropna().values
    ki = int(x.sum())
    rec = {'id': idx, 'k': ki, 'runs': np.nan, 'p': np.nan}
    if ki >= 2:
        res = st.permutation_test((x,), n_runs, permutation_type='pairings',
                                  vectorized=True, n_resamples=N_PERM,
                                  alternative='less', random_state=rng)
        rec.update(runs=int(res.statistic), p=res.pvalue)
    rows.append(rec)
runs = pd.DataFrame(rows).set_index('id')

ok = runs['p'].notna()
runs['p_fdr'] = np.nan
runs.loc[ok, 'p_fdr'] = st.false_discovery_control(runs.loc[ok, 'p'], method='bh')
runs['conclusion'] = 'not tested (k < 2)'
runs.loc[ok, 'conclusion'] = np.where(runs.loc[ok, 'p_fdr'] < 0.05,
                                      'clustered', 'compatible with independence')
print(runs['conclusion'].value_counts().to_string())
print("  Participants with significant clustering (FDR < 0.05):")
print(runs[runs['conclusion'] == 'clustered'][['k', 'runs', 'p', 'p_fdr']].round(4).to_string())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
ax1.ecdf(runs.loc[ok, 'p_fdr'], color=COLORS[1], lw=2)
ax1.axvline(0.05, color=COLORS[0], ls='--', alpha=0.7)
ax1.set_xlabel('FDR-adjusted p-value')
ax1.set_ylabel('Cumulative proportion')
order = ['compatible with independence', 'clustered', 'not tested (k < 2)']
counts = runs['conclusion'].value_counts().reindex(order, fill_value=0)
bars = ax2.bar(['Independent', 'Clustered', 'Not tested'], counts.values,
               color=COLORS[4], edgecolor=COLORS[3], lw=0.8)
ax2.bar_label(bars)
ax2.set_ylabel('Number of children')
plt.savefig("Figure2.pdf", format="pdf", bbox_inches="tight")
plt.show()

# =============================================================================
#   2. HOMOGENEITY ACROSS TRIALS: COCHRAN'S Q
#   eta2_Q = Q / (N (n - 1)); repeated without the first N_INITIAL trials.
# =============================================================================
print("\n>>> 2. Cochran's Q")
M = E.dropna(axis=1)
for name, Msub in [('all trials', M),
                   (f'without the first {N_INITIAL} trials', M.iloc[:, N_INITIAL:])]:
    rq = cochrans_q(Msub.values)
    Nq, nq = Msub.shape
    print(f"  {name}: Q = {rq.statistic:.2f}, df = {nq - 1}, p = {rq.pvalue:.3g}, "
          f"eta2_Q = {rq.statistic / (Nq * (nq - 1)):.4f}")

prop = M.mean(axis=0).values
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.scatter(np.arange(len(prop)), prop, color=COLORS[1], s=30,
           edgecolor=COLORS[3], linewidths=0.5, label='Error proportion')
ax.axhline(prop.mean(), color=COLORS[0], ls='--', lw=1.5, label='Global mean')
ax.axvline(N_INITIAL - 0.5, color='0.4', ls=':', lw=1.2)
ax.set_xlabel('Trial position')
ax.set_ylabel('Error proportion')
ax.legend()
plt.savefig("Figure3.pdf", format="pdf", bbox_inches="tight")
plt.show()

# =============================================================================
#   3. LOGIT-NORMAL-BINOMIAL MODEL
# =============================================================================
GH_X, GH_W = hermgauss(N_GH)
LOG_GH_W = np.log(GH_W) - 0.5 * np.log(np.pi)


def lnb_logpmf(kk, nn, m, s):
    t = m + np.sqrt(2) * s * GH_X
    return logsumexp(st.binom.logpmf(np.asarray(kk)[:, None], nn, expit(t)) + LOG_GH_W, axis=1)


def lnb_pmf_all(nn, m, s):
    pmf = np.exp(lnb_logpmf(np.arange(nn + 1), nn, m, s))
    return pmf / pmf.sum()


def fit_lnb(kk, nn, guess=(-3.5, 0.8)):
    vals, cnt = np.unique(kk, return_counts=True)
    nll = lambda q: -np.dot(cnt, lnb_logpmf(vals, nn, q[0], np.exp(q[1])))
    res = opt.minimize(nll, x0=[guess[0], np.log(guess[1])], method='L-BFGS-B')
    return res.x[0], np.exp(res.x[1]), -res.fun


def rvs_lnb(nn, m, s, size, rng):
    return rng.binomial(nn, expit(m + s * rng.standard_normal(size)))


def describe_fit(name, kk, nn, m, s):
    pmf = lnb_pmf_all(nn, m, s)
    print(f"  {name}: N = {len(kk)}, n = {nn}, m = {m:.4f}, s = {s:.4f}, "
          f"median propensity = {expit(m):.4f}, mean propensity = {np.dot(np.arange(nn + 1), pmf) / nn:.4f}")


def n_classes(pmf, NN):
    expected = NN * pmf
    c = int(np.argmax(expected < MIN_EXPECTED))
    while c > 1 and NN * pmf[c:].sum() < MIN_EXPECTED:
        c -= 1
    return c


def chi2_stat(kk, pmf, c):
    observed = np.bincount(np.minimum(kk, c), minlength=c + 1)
    expected = len(kk) * np.append(pmf[:c], pmf[c:].sum())
    return st.chisquare(observed, expected).statistic


print("\n>>> 3. Logit-normal-Binomial fit")
m_hat, s_hat, ll_lnb = fit_lnb(k, n)
describe_fit('all participants', k, n, m_hat, s_hat)
pmf_hat = lnb_pmf_all(n, m_hat, s_hat)

c = n_classes(pmf_hat, N)
X2 = chi2_stat(k, pmf_hat, c)
print(f"  Goodness of fit (parametric bootstrap, B = {N_BOOT})")
sims, pars = np.empty(N_BOOT), np.empty((N_BOOT, 2))
for i in range(N_BOOT):
    kb = rvs_lnb(n, m_hat, s_hat, N, rng)
    mb, sb, _ = fit_lnb(kb, n, guess=(m_hat, s_hat))
    pars[i] = mb, sb
    sims[i] = chi2_stat(kb, lnb_pmf_all(n, mb, sb), c)
p_boot = (1 + np.sum(sims >= X2)) / (N_BOOT + 1)
ci_m, ci_s = np.percentile(pars, [2.5, 97.5], axis=0).T
print(f"  X2 = {X2:.3f} ({c + 1} classes), bootstrap p = {p_boot:.4f}")
print(f"  95% CI m [{ci_m[0]:.4f}, {ci_m[1]:.4f}], s [{ci_s[0]:.4f}, {ci_s[1]:.4f}]")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
xv = np.arange(k.max() + 1)
ax1.bar(xv, np.bincount(k, minlength=len(xv)), color=COLORS[4], edgecolor='k',
        label='Observed', zorder=2)
ax1.plot(xv, N * pmf_hat[xv], '.-', color=COLORS[3], markersize=8,
         label='Logit-normal-Binomial fit', zorder=3)
ax1.set_xlabel('Number of errors')
ax1.set_ylabel('Frequency')
ax1.legend()
fitted = st.rv_discrete(values=(np.arange(n + 1), pmf_hat))
st.probplot(k, dist=fitted, plot=ax2, rvalue=True)
ax2.get_lines()[0].set(color=COLORS[0], markerfacecolor='none')
ax2.get_lines()[1].set(color=COLORS[3], linewidth=2)
ax2.set_xlabel('Theoretical quantiles')
ax2.set_ylabel('Observed errors')
ax2.set_title('')
plt.savefig("Figure4.pdf", format="pdf", bbox_inches="tight")
plt.show()

# =============================================================================
#   4. PARTICIPANTS INCOMPATIBLE WITH THE FITTED MODEL AND SENSITIVITY FITS
#   p_i = P(K >= k_i) under the model fitted to the other N-1 participants.
#   Under the null hypothesis that participant i is an exchangeable member of
#   the reference population, p_i is super-uniform (discrete statistic) and,
#   since participants are independent, Benjamini-Hochberg controls the false
#   discovery rate at 0.05.
# =============================================================================
print("\n>>> 4. Participants incompatible with the fitted model")
p_loo = np.empty(N)
for i in range(N):
    mi, si, _ = fit_lnb(np.delete(k, i), n, guess=(m_hat, s_hat))
    p_loo[i] = min(1.0, lnb_pmf_all(n, mi, si)[k[i]:].sum())
p_fdr = st.false_discovery_control(p_loo, method='bh')
inc = p_fdr < 0.05

tail = pd.DataFrame({'k': k, 'p_loo': p_loo, 'p_fdr': p_fdr, 'incompatible': inc},
                    index=E.index)
print(tail.sort_values('k', ascending=False).head(8).to_string(
    formatters={col: '{:.2e}'.format for col in ['p_loo', 'p_fdr']}))
print(f"  Incompatible (leave-one-out, BH q = {0.05}): {inc.sum()} participants, "
      f"k = {sorted(k[inc].tolist())}")

print("\n  Sensitivity fits")
if inc.any():
    m_s, s_s, _ = fit_lnb(k[~inc], n, guess=(m_hat, s_hat))
    describe_fit('without incompatible participants', k[~inc], n, m_s, s_s)
k_init = M.iloc[:, N_INITIAL:].sum(axis=1).astype(int).values
n_init = M.shape[1] - N_INITIAL
m_i, s_i, _ = fit_lnb(k_init, n_init, guess=(m_hat, s_hat))
describe_fit(f'without the first {N_INITIAL} trials', k_init, n_init, m_i, s_i)

# =============================================================================
#   5. PER-PARTICIPANT RESULTS OF THE ERROR BLOCK
# =============================================================================
tail['runs_conclusion'] = runs['conclusion'].values
tail.to_csv('error_results.csv')
print("\n  Saved: error_results.csv")