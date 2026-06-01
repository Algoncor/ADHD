# =============================================================================
#                              DATA ROUTE
# =============================================================================

# Example 
path = r'C:\Users\gonza\Documents\rt_analysis\synthetic_data.csv'


# =============================================================================
#                              LIBRARIES
# =============================================================================
import numpy as np
import pandas as pd
import scipy.stats as st
import scipy.optimize as opt
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from statsmodels.sandbox.stats.runs import runstest_1samp
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import cochrans_q
from itertools import combinations
import os
from scipy.special import logit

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
sns.set_palette(COLORS)
OUT = os.getcwd()

# =============================================================================
#                     TRUNCATED EX-GAUSSIAN DISTRIBUTION
# =============================================================================
class exponnorm_trunc_gen(st.rv_continuous):
    def __init__(self, a=0, b=2500, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.a, self.b = a, b

    def _norm_consts(self, K, mu, sigma):
        """CDF at truncation bounds and their difference."""
        fa = st.exponnorm.cdf(self.a, K, loc=mu, scale=sigma)
        fb = st.exponnorm.cdf(self.b, K, loc=mu, scale=sigma)
        diff = np.where((fb - fa) == 0, 1e-10, fb - fa)
        return fa, fb, diff

    def _pdf(self, x, K, mu, sigma):
        fa, _, diff = self._norm_consts(K, mu, sigma)
        return st.exponnorm.pdf(x, K, loc=mu, scale=sigma) / diff

    def _cdf(self, x, K, mu, sigma):
        fa, _, diff = self._norm_consts(K, mu, sigma)
        return np.clip((st.exponnorm.cdf(x, K, loc=mu, scale=sigma) - fa) / diff, 0, 1)

    def _ppf(self, q, K, mu, sigma):
        fa, _, diff = self._norm_consts(K, mu, sigma)
        return np.clip(st.exponnorm.ppf(fa + q * diff, K, loc=mu, scale=sigma), self.a, self.b)

    def _get_support(self, *args, **kwargs):
        return self.a, self.b

    def _argcheck(self, K, mu, sigma):
        return (K > 0) & (sigma > 0)

    def neg_log_likelihood(self, params, data):
        K, mu, sigma = params
        if K <= 0 or sigma <= 0:
            return np.inf
        return -np.sum(np.log(np.clip(self.pdf(data, K, mu, sigma), 1e-300, None)))

    def fit(self, data):
        init = [1, np.mean(data), np.std(data)]
        res = opt.minimize(self.neg_log_likelihood, init, method='Nelder-Mead', args=(data,))
        if not res.success:
            raise RuntimeError(res.message)
        return res.x  # K, mu, sigma


exponnorm_trunc = exponnorm_trunc_gen(name='exponnorm_trunc')

# =============================================================================
#                         DATA LOADING & PREPROCESSING
# =============================================================================
df = pd.read_csv(path, index_col='id')

df_rt = df[df['rt'] > 0].copy()

df['is_error'] = df['rt'] < 0
df['success'] = (~df['is_error']).astype(int)
df['stimulus'] = df.groupby('id').cumcount()

all_ids = df.index.unique()
errors_by_child = (df[df['is_error']]
                   .groupby('id')['is_error'].count()
                   .reindex(all_ids, fill_value=0))

df_matrix = df.reset_index().pivot(index='id', columns='stimulus', values='success')

# =============================================================================
#                     ERROR DISTRIBUTION: BETA-BINOMIAL FIT
# =============================================================================
print("\n>>> Error distribution")
freq = errors_by_child.value_counts().sort_index()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
ax1.bar(freq.index, freq.values,
        color=COLORS[4], edgecolor=COLORS[3], linewidth=0.5, zorder=2)
ax1.set_xlabel('Number of errors')
ax1.set_ylabel('Number of children')
ax2.boxplot(errors_by_child.values, vert=False,
            patch_artist=True,
            boxprops=dict(facecolor=COLORS[4], color=COLORS[3]),
            medianprops=dict(color=COLORS[0], linewidth=2),
            whiskerprops=dict(color=COLORS[3]),
            capprops=dict(color=COLORS[3]),
            flierprops=dict(marker='o', markerfacecolor='none',
                            markeredgecolor=COLORS[3], markersize=4))
ax2.set_xlabel('Number of errors')
ax2.set_ylim(0.7, 1.3)
ax2.set_yticks([])
plt.show()
# plt.savefig(os.path.join(OUT, 'error_dist.pdf'), format='pdf', bbox_inches='tight')
# plt.close()

errors_filter = errors_by_child[errors_by_child < 20]
N_ERR = len(errors_filter)
N_TRIALS = 166
N_SIM = 2_500

# --- Fit ---
params_bb = st.fit(st.betabinom, errors_filter, bounds=[(N_TRIALS, N_TRIALS), (1e-6, 1e3), (1e-6, 1e3)])
n_bb, a_bb, b_bb, _ = params_bb.params
n_bb = int(n_bb)
print(f"    Beta-Binomial: n={n_bb}, a={a_bb:.4f}, b={b_bb:.4f}")

bins_err = np.arange(0, errors_filter.max() + 2)
obs_counts, _ = np.histogram(errors_filter, bins=bins_err)
vals = bins_err[:-1]
exp_counts = st.betabinom.pmf(vals, n_bb, a_bb, b_bb) * N_ERR

# --- Monte Carlo goodness-of-fit ---
mask_exp = exp_counts > 0
chi2_obs = np.sum((obs_counts[mask_exp] - exp_counts[mask_exp]) ** 2 / exp_counts[mask_exp])
chi2_sim = np.array([
    np.sum((np.histogram(st.betabinom.rvs(n_bb, a_bb, b_bb, size=N_ERR), bins=bins_err)[0][mask_exp]
            - exp_counts[mask_exp]) ** 2 / exp_counts[mask_exp])
    for _ in range(N_SIM)
])
p_mc = np.mean(chi2_sim >= chi2_obs)
print(f"    Chi2={chi2_obs:.3f}, MC p-value={p_mc:.4f}")

# --- Monte Carlo CIs for a and b ---
print(f"    Computing {N_SIM} MC bootstrap CIs for Beta-Binomial parameters...")
boot_a, boot_b = [], []
for _ in range(N_SIM):
    sample = st.betabinom.rvs(n_bb, a_bb, b_bb, size=N_ERR)
    try:
        res = st.fit(st.betabinom, sample, bounds=[(N_TRIALS, N_TRIALS), (1e-6, 1e3), (1e-6, 1e3)])
        boot_a.append(res.params[1])
        boot_b.append(res.params[2])
    except Exception:
        pass

ci_a = np.nanpercentile(boot_a, [2.5, 97.5])
ci_b = np.nanpercentile(boot_b, [2.5, 97.5])
print(f"    95% CI  a: [{ci_a[0]:.4f}, {ci_a[1]:.4f}]  (point est: {a_bb:.4f})")
print(f"    95% CI  b: [{ci_b[0]:.4f}, {ci_b[1]:.4f}]  (point est: {b_bb:.4f})")

# --- Plots ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))   # antes (18, 7)
ax1.bar(vals, obs_counts, color=COLORS[4], edgecolor='k', label='Observed', zorder=2)
ax1.plot(vals, exp_counts, '.-', color=COLORS[3], lw=2, markersize=10, label='Beta-Binomial fit', zorder=3)
ax1.set_xticks(np.arange(0, len(vals), 4))
ax1.set_xticklabels(np.arange(0, len(vals), 4))
ax1.set_xlabel('Number of errors')
ax1.set_ylabel('Frequency')
ax1.legend()
st.probplot(errors_filter, sparams=(n_bb, a_bb, b_bb, 0), dist=st.betabinom, plot=ax2, rvalue=True)
ax2.get_lines()[0].set(color=COLORS[0], markerfacecolor='none')
ax2.get_lines()[1].set(color=COLORS[3], linewidth=2)
ax2.set_xlabel('Theoretical Quantiles')
ax2.set_ylabel('Observed Errors')
ax2.set_title('')
plt.tight_layout()
plt.show()
#plt.savefig(os.path.join(OUT, 'error_fit.pdf'), format='pdf', bbox_inches='tight')
#plt.close()

# =============================================================================
#                 LATENT PROFILE ANALYSIS (LPA) ON RT PARAMETERS
# =============================================================================
print("\n>>> LPA (RT)")

def fit_exgauss(group):
    try:
        K, mu, sigma = exponnorm_trunc.fit(group['rt'].values)
        return pd.Series({'mu': mu, 'sigma': sigma, 'tau': K * sigma})
    except Exception:
        return pd.Series({'mu': np.nan, 'sigma': np.nan, 'tau': np.nan})

X_params = df_rt.groupby('id').apply(fit_exgauss).dropna()
X_params['pi'] = logit((a_bb + errors_by_child) / (a_bb + b_bb + N_TRIALS))

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_params)

# --- AICc curve ---
def aicc(gmm, X):
    n = X.shape[0]
    k = gmm._n_parameters()
    ll = gmm.score(X) * n  # log-likelihood total
    aic = 2 * k - 2 * ll
    return aic + (2 * k * (k + 1)) / (n - k - 1)

n_range = range(1, 7)
aiccs = []
for n in n_range:
    gmm = GaussianMixture(n_components=n, covariance_type='full',
                          random_state=123, max_iter=3000, tol=1e-12).fit(X_scaled)
    aiccs.append(aicc(gmm, X_scaled))

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(n_range, aiccs, marker='o', color=COLORS[1], lw=2)
ax.set_xlabel('Number of profiles')
ax.set_ylabel('AICc')
ax.set_xticks(n_range)
plt.show()
# plt.savefig(os.path.join(OUT, 'aiccs.pdf'), format='pdf', bbox_inches='tight')
# plt.close()

# --- Shapiro tests ---
BEST_N = 2
lpa = GaussianMixture(n_components=BEST_N, covariance_type='full',
                      random_state=123, max_iter=3000, tol=1e-12).fit(X_scaled)
X_params['profile'] = lpa.predict(X_scaled)

for p in range(BEST_N):
    mask = X_params['profile'] == p
    n_p = mask.sum()
    pvals = {}
    for var in ['mu', 'sigma', 'tau', 'pi']:
        _, pv = st.shapiro(X_params.loc[mask, var])
        pvals[var] = pv
    print(f"{p:<10} {n_p:<6} {pvals['mu']:>10.4f} {pvals['sigma']:>10.4f} "
          f"{pvals['tau']:>10.4f} {pvals['pi']:>10.4f}")

# --- Best model ---
BEST_N = 3
lpa = GaussianMixture(n_components=BEST_N, covariance_type='full',
                      random_state=123, max_iter=3000, tol=1e-12).fit(X_scaled)
X_params['profile'] = lpa.predict(X_scaled)

for p in range(BEST_N):
    mask = X_params['profile'] == p
    n_p = mask.sum()
    pvals = {}
    for var in ['mu', 'sigma', 'tau', 'pi']:
        _, pv = st.shapiro(X_params.loc[mask, var])
        pvals[var] = pv
    print(f"{p:<10} {n_p:<6} {pvals['mu']:>10.4f} {pvals['sigma']:>10.4f} "
          f"{pvals['tau']:>10.4f} {pvals['pi']:>10.4f}")

# --- Monte Carlo CIs for GMM means (in original scale) ---
print(f"    Computing {N_SIM} MC bootstrap CIs for GMM profile means...")
param_names = ['mu', 'sigma', 'tau', 'pi']
boot_means = {p: {param: [] for param in param_names} for p in range(BEST_N)}

rng = np.random.default_rng(42)
for _ in range(N_SIM):
    idx = rng.choice(len(X_scaled), size=len(X_scaled), replace=True)
    X_boot = X_scaled[idx]
    try:
        gmm_boot = GaussianMixture(n_components=BEST_N, covariance_type='full',
                                   random_state=123, max_iter=3000, tol=1e-12).fit(X_boot)
        # Recover original-scale means
        means_orig = scaler.inverse_transform(gmm_boot.means_)
        # Match components by proximity to original means (avoid label switching)
        orig_means = scaler.inverse_transform(lpa.means_)
        order = []
        for ref in orig_means:
            dists = [np.linalg.norm(means_orig[j] - ref) for j in range(BEST_N)]
            order.append(np.argmin(dists))
        for p_ref, p_boot in enumerate(order):
            for k, param in enumerate(param_names):
                boot_means[p_ref][param].append(means_orig[p_boot, k])
    except Exception:
        pass

print("\n    95% Bootstrap CIs for GMM profile means (original scale):")
for p in range(BEST_N):
    print(f"    Profile {p}:")
    for param in param_names:
        vals_b = boot_means[p][param]
        ci = np.nanpercentile(vals_b, [2.5, 97.5])
        orig_val = scaler.inverse_transform(lpa.means_)[p, param_names.index(param)]
        print(f"      {param}: {orig_val:.3f}  95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")

# --- Profile plot ---
counts_pct = X_params['profile'].value_counts(normalize=True) * 100
legend_labels = {i: f'Profile {chr(65 + i)} ({counts_pct[i]:.1f}%)' for i in range(BEST_N)}
#legend_labels = {i: f'Profile {i} ({counts_pct[i]:.1f}%)' for i in range(BEST_N)}

X_scaled_df = pd.DataFrame(X_scaled, columns=[r'$\mu$', r'$\sigma$', r'$\tau$', r'$\mathrm{logit}(\pi)$'], index=X_params.index)
X_scaled_df['profile'] = X_params['profile']
df_melt = X_scaled_df.melt(id_vars='profile', var_name='Parameter', value_name='Z-score')

g = sns.catplot(data=df_melt, x='profile', y='Z-score', col='Parameter',
                kind='box', palette=COLORS[:BEST_N], height=4, aspect=0.65,
                showfliers=False, linewidth=1.5, width=0.6,
                medianprops={'color': 'black', 'linewidth': 1.5})
g.set_titles("{col_name}")
g.set_axis_labels("", "Z-score")
for ax in g.axes.flat:
    ax.axhline(0, color='black', lw=0.8, alpha=0.3)
legend_elements = [Line2D([0], [0], color=COLORS[i], lw=4, label=legend_labels[i]) for i in range(BEST_N)]
g.fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.05),
             ncol=BEST_N, frameon=False)
plt.subplots_adjust(bottom=0.15)
for ax in g.axes.flat:
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['A', 'B', 'C'])
plt.show()
# plt.savefig(os.path.join(OUT, 'param_profiles.pdf'), format='pdf', bbox_inches='tight')
# plt.close()

# =============================================================================
#                     RANDOMNESS & ITEM DIFFICULTY
# =============================================================================
print("\n>>> Runs test")

runs_results = []
for idx, row in df_matrix.iterrows():
    row_clean = row.dropna()
    if len(np.unique(row_clean)) < 2:
        runs_results.append({'id': idx, 'p_value': np.nan, 'statistic': np.nan})
    else:
        z, p = runstest_1samp(row_clean, cutoff=0.5)
        runs_results.append({'id': idx, 'p_value': p, 'statistic': z})

df_runs = pd.DataFrame(runs_results).set_index('id')
mask_valid = df_runs['p_value'].notna()
reject, pvals_corr, _, _ = multipletests(df_runs.loc[mask_valid, 'p_value'], alpha=0.05, method='fdr_bh')
df_runs.loc[mask_valid, 'p_value_adj'] = pvals_corr
df_runs['conclusion'] = 'Constant'
df_runs.loc[mask_valid, 'conclusion'] = np.where(reject, 'Non-random', 'Random')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
sns.ecdfplot(df_runs['p_value_adj'].dropna(), color=COLORS[1], lw=2, ax=ax1)
ax1.axvline(0.05, color=COLORS[0], linestyle='--', alpha=0.7)
ax1.set_xlabel('Adjusted p-value')
ax1.set_ylabel('Cumulative proportion')
summary = df_runs['conclusion'].value_counts()
order = ['Random', 'Non-random', 'Constant']
bars = ax2.bar(order, [summary.get(c, 0) for c in order],
               color=COLORS[4], edgecolor=COLORS[3], lw=0.8, zorder=3)
ax2.set_ylabel('Number of individuals')
for bar in bars:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.5, str(int(h)),
             ha='center', va='bottom')
plt.show()
# plt.savefig(os.path.join(OUT, 'runs.pdf'), format='pdf', bbox_inches='tight')
# plt.close()

# --- Item difficulty ---
matrix_clean = df_matrix.dropna(axis=1)
item_diff = 1 - matrix_clean.mean(axis=0)

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.scatter(range(len(item_diff)), item_diff,
           color=COLORS[1], s=30, edgecolor=COLORS[3], linewidths=0.5,
           label='Item difficulty')
ax.axhline(item_diff.mean(), color=COLORS[0], linestyle='--', lw=1.5,
           label='Global mean')
ax.set_xlabel('Stimulus order')
ax.set_ylabel('Error proportion')
ax.legend()
plt.show()
# plt.savefig(os.path.join(OUT, 'itemmap.pdf'), format='pdf', bbox_inches='tight')
# plt.close()

res_cochran = cochrans_q(matrix_clean)
eta_sq = res_cochran.statistic / (matrix_clean.shape[0] * (matrix_clean.shape[1] - 1))
print(f"    Cochran's Q={res_cochran.statistic:.2f}, p={res_cochran.pvalue:.4e}, eta²={eta_sq:.4f}")

# =============================================================================
#                          FINAL COMPARATIVE ANALYSIS
# =============================================================================
print("\n>>> Final comparative")

df_final = X_params.copy()
df_final = df_final.join(df_runs[['conclusion']])

print("\nProfile summary:")
print(df_final.groupby('profile')[['mu', 'sigma', 'tau', 'pi']].mean().round(3))

# --- Kruskal-Wallis: errors by profile ---
print("\nKruskal-Wallis tests by variable:")
print(f"{'Variable':<10} {'H':>10} {'p-value':>12} {'η²':>8}")
print("-" * 42)

for var in ['mu', 'sigma', 'tau', 'pi']:
    groups = [df_final.loc[df_final['profile'] == i, var] for i in range(BEST_N)]
    h_stat, p_kw = st.kruskal(*groups)
    eta_sq = h_stat / (len(df_final) - 1)
    print(f"{var:<10} {h_stat:>10.4f} {p_kw:>12.4e} {eta_sq:>8.4f}")

# --- Post-hoc Mann-Whitney with FDR ---
pairs = list(combinations(sorted(df_final['profile'].unique()), 2))

for var in ['mu', 'sigma', 'tau', 'pi']:
    p_values, statistics, rb_values = [], [], []
    for p1, p2 in pairs:
        g1 = df_final.loc[df_final['profile'] == p1, var]
        g2 = df_final.loc[df_final['profile'] == p2, var]
        stat, p = st.mannwhitneyu(g1, g2, alternative='two-sided')
        # Rank biserial correlation
        n1, n2 = len(g1), len(g2)
        rb = 1 - (2 * stat) / (n1 * n2)
        statistics.append(stat)
        p_values.append(p)
        rb_values.append(rb)

    _, pvals_corr, _, _ = multipletests(p_values, alpha=0.05, method='fdr_bh')

    print(f"\n--- {var} ---")
    print(f"{'Comparison':<22} {'U':>10} {'p (FDR)':>12} {'Rank Biserial':>14}")
    print("-" * 60)
    for i, (p1, p2) in enumerate(pairs):
        print(f"Profile {p1} vs {p2}      {statistics[i]:>10.1f} "
              f"{pvals_corr[i]:>12.4e} {rb_values[i]:>14.3f}")

# --- Chi-square: profiles vs. randomness ---
contingency = pd.crosstab(df_final['profile'], df_final['conclusion'])
chi2, p, dof, _ = st.chi2_contingency(contingency)
n = contingency.sum().sum()
phi2 = chi2 / n
r, k = contingency.shape
phi2_corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
r_corr = r - (r - 1) ** 2 / (n - 1)
k_corr = k - (k - 1) ** 2 / (n - 1)
v_cramer = np.sqrt(phi2_corr / min(k_corr - 1, r_corr - 1))

print(f"\nChi-square (profiles vs. randomness): χ²={chi2:.4f}, df={dof}, p={p:.4f}, V={v_cramer:.4f}")
print("\n>>> Analysis complete.")

# =============================================================================
#                          LINEAR REGRESSION
# =============================================================================
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.diagnostic import linear_reset
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats import pearsonr


X = X_params[['mu', 'sigma', 'tau']]
X = sm.add_constant(X)
y = X_params['pi']

model = sm.OLS(y, X)
results = model.fit()

print(results.summary().tables[1])
print(f"\nR-squared (R2): {results.rsquared:.4f}")
print(f"Adjusted R-squared: {results.rsquared_adj:.4f}")
print(f"F-statistic: {results.fvalue:.2f} (p-value: {results.f_pvalue:.4e})")

residuals = results.resid
fitted_values = results.fittedvalues

sw_stat, sw_p = st.shapiro(residuals)
print(f"Normality of Residuals (Shapiro-Wilk): W = {sw_stat:.4f}, p-value = {sw_p:.4f}")

bp_stat, bp_p, _, _ = het_breuschpagan(residuals, X)
print(f"Homoscedasticity (Breusch-Pagan): LM = {bp_stat:.4f}, p-value = {bp_p:.4f}")

reset_results = linear_reset(results, power=2)
print(f"Estadístico F: {float(reset_results.statistic):.4f}, p-valor: {float(reset_results.pvalue):.4f}")

dw_stat = durbin_watson(residuals)
print(f"Independence of Errors (Durbin-Watson): DW = {dw_stat:.4f}")

vif = pd.DataFrame({
    'Variable': ['mu', 'sigma', 'tau'],
    'VIF': [variance_inflation_factor(X.values, i+1) for i in range(3)]  # i+1 para saltar la constante
})
print(vif)

fig, axs = plt.subplots(2, 2, figsize=(12, 9))

axs[0, 0].scatter(fitted_values, residuals,
                  color=COLORS[1], alpha=0.6, edgecolors='none', s=20)
axs[0, 0].axhline(0, color=COLORS[3], linestyle='--', linewidth=1.2)
axs[0, 0].set_xlabel('Fitted values')
axs[0, 0].set_ylabel('Residuals')

qq = sm.qqplot(residuals, line='s', ax=axs[0, 1],
               markerfacecolor='none', markeredgecolor=COLORS[0], alpha=0.8)
axs[0, 1].get_lines()[1].set(color=COLORS[3], linewidth=1.5)
xy = axs[0, 1].get_lines()[0].get_xydata()
r, _ = pearsonr(xy[:, 0], xy[:, 1])
axs[0, 1].text(0.65, 0.05, f'$R^2 = {r**2:.4f}$',
               transform=axs[0, 1].transAxes)

axs[1, 0].hist(residuals, bins=15, density=True,
               color=COLORS[4], edgecolor=COLORS[3], linewidth=0.5,
               rwidth=0.9, label='Residuals')
x_axis = np.linspace(*axs[1, 0].get_xlim(), 100)
axs[1, 0].plot(x_axis, st.norm.pdf(x_axis, np.mean(residuals), np.std(residuals)),
               color=COLORS[0], linewidth=2, label='Normal fit')
axs[1, 0].set_xlabel('Residuals')
axs[1, 0].set_ylabel('Density')
axs[1, 0].legend()

standardized_residuals = np.sqrt(np.abs(residuals / np.std(residuals)))
axs[1, 1].scatter(fitted_values, standardized_residuals,
                  color=COLORS[1], alpha=0.6, edgecolors='none', s=20)
axs[1, 1].set_xlabel('Fitted values')
axs[1, 1].set_ylabel(r'$\sqrt{|\mathrm{Standardised\ residuals}|}$')

# Etiquetas de panel
for ax, label in zip(axs.flat, ['(a)', '(b)', '(c)', '(d)']):
    ax.text(-0.08, 1.04, label, transform=ax.transAxes,
            fontsize=10, fontweight='bold', va='bottom', ha='left')

plt.show()
#plt.savefig(os.path.join(OUT, 'linreg.pdf'), format='pdf', bbox_inches='tight')
#plt.close()