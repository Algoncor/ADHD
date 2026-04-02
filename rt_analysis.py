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

# =============================================================================
#                              PLOT STYLE
# =============================================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 14,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'figure.autolayout': True
})
sns.set_palette("Set1")
COLORS = sns.color_palette("Set1")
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
path = r'C:\Users\gonza\Documents\rt_analysis\synthetic_data.csv'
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
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

ax1.bar(vals, obs_counts, color=COLORS[1], edgecolor='k', label='Observed', zorder=2)
ax1.plot(vals, exp_counts, '.-', color=COLORS[0], lw=2, markersize=10, label='Beta-Binomial fit', zorder=3)
ax1.set_xticks(np.arange(0, len(vals), 4))
ax1.set_xticklabels(np.arange(0, len(vals), 4))
ax1.set_xlabel('Number of errors')
ax1.set_ylabel('Frequency')
ax1.legend()

st.probplot(errors_filter, sparams=(n_bb, a_bb, b_bb, 0), dist=st.betabinom, plot=ax2, rvalue=True)
ax2.get_lines()[0].set(color=COLORS[1], markerfacecolor='none')
ax2.get_lines()[1].set(color=COLORS[0], linewidth=2)
ax2.set_xlabel('Theoretical Quantiles')
ax2.set_ylabel('Observed Errors')
ax2.set_title('')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'error_fit.pdf'), format='pdf', bbox_inches='tight')
plt.close()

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

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_params)

# --- BIC curve ---
n_range = range(1, 7)
bics = []
for n in n_range:
    gmm = GaussianMixture(n_components=n, covariance_type='full',
                          random_state=123, max_iter=1000, tol=1e-9)
    bics.append(gmm.fit(X_scaled).bic(X_scaled))

plt.figure(figsize=(10, 6))
plt.plot(n_range, bics, marker='o', color=COLORS[1], lw=2)
plt.xlabel('Number of profiles')
plt.ylabel('BIC')
plt.xticks(n_range)
plt.savefig(os.path.join(OUT, 'bics.pdf'), format='pdf', bbox_inches='tight')
plt.close()

# --- Best model ---
BEST_N = 3
lpa = GaussianMixture(n_components=BEST_N, covariance_type='full',
                      random_state=123, max_iter=1000, tol=1e-9).fit(X_scaled)
X_params['profile'] = lpa.predict(X_scaled)

# --- Monte Carlo CIs for GMM means (in original scale) ---
print(f"    Computing {N_SIM} MC bootstrap CIs for GMM profile means...")
param_names = ['mu', 'sigma', 'tau']
boot_means = {p: {param: [] for param in param_names} for p in range(BEST_N)}

rng = np.random.default_rng(42)
for _ in range(N_SIM):
    idx = rng.choice(len(X_scaled), size=len(X_scaled), replace=True)
    X_boot = X_scaled[idx]
    try:
        gmm_boot = GaussianMixture(n_components=BEST_N, covariance_type='full',
                                   random_state=123, max_iter=500, tol=1e-6).fit(X_boot)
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
legend_labels = {i: f'Profile {i} ({counts_pct[i]:.1f}%)' for i in range(BEST_N)}

X_scaled_df = pd.DataFrame(X_scaled, columns=[r'$\mu$', r'$\sigma$', r'$\tau$'], index=X_params.index)
X_scaled_df['profile'] = X_params['profile']
df_melt = X_scaled_df.melt(id_vars='profile', var_name='Parameter', value_name='Z-score')

g = sns.catplot(data=df_melt, x='profile', y='Z-score', col='Parameter',
                kind='box', palette='Set1', height=5, aspect=0.7,
                showfliers=False, linewidth=1.2, width=0.6,
                medianprops={'color': 'black', 'linewidth': 1.5})
g.set_titles("{col_name}")
g.set_axis_labels("", "Z-score")
for ax in g.axes.flat:
    ax.axhline(0, color='black', lw=0.8, alpha=0.3)
legend_elements = [Line2D([0], [0], color=COLORS[i], lw=4, label=legend_labels[i]) for i in range(BEST_N)]
g.fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.05),
             ncol=BEST_N, frameon=False)
plt.subplots_adjust(bottom=0.15)
plt.savefig(os.path.join(OUT, 'param_profiles.pdf'), format='pdf', bbox_inches='tight')
plt.close()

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

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

sns.ecdfplot(df_runs['p_value_adj'].dropna(), color=COLORS[1], lw=2, ax=ax1)
ax1.axvline(0.05, color=COLORS[0], linestyle='--', alpha=0.5)
ax1.set_xlabel('Adjusted p-value')
ax1.set_ylabel('Cumulative proportion')

summary = df_runs['conclusion'].value_counts()
order = ['Random', 'Non-random', 'Constant']
bars = ax2.bar(order, [summary.get(c, 0) for c in order],
               color=COLORS[1], edgecolor='black', zorder=3)
ax2.set_ylabel('Number of individuals')
for bar in bars:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.5, str(int(h)), ha='center', va='bottom')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'runs.pdf'), format='pdf', bbox_inches='tight')
plt.close()

# --- Item difficulty ---
matrix_clean = df_matrix.dropna(axis=1)
item_diff = 1 - matrix_clean.mean(axis=0)

plt.figure(figsize=(10, 6))
plt.scatter(range(len(item_diff)), item_diff, color=COLORS[1], s=40, edgecolor='k', label='Item difficulty')
plt.axhline(item_diff.mean(), color=COLORS[0], linestyle='--', lw=2, label='Global mean')
plt.xlabel('Stimulus order')
plt.ylabel('Error proportion')
plt.legend()
plt.savefig(os.path.join(OUT, 'itemmap.pdf'), format='pdf', bbox_inches='tight')
plt.close()

res_cochran = cochrans_q(matrix_clean)
eta_sq = res_cochran.statistic / (matrix_clean.shape[0] * (matrix_clean.shape[1] - 1))
print(f"    Cochran's Q={res_cochran.statistic:.2f}, p={res_cochran.pvalue:.4e}, eta²={eta_sq:.4f}")

# =============================================================================
#                          FINAL COMPARATIVE ANALYSIS
# =============================================================================
print("\n>>> Final comparative")

df_final = X_params.copy()
df_final['total_errors'] = errors_by_child
df_final = df_final.join(df_runs[['conclusion']])

print("\nKendall correlations:")
print(df_final[['mu', 'sigma', 'tau', 'total_errors']].corr(method='kendall'))

print("\nProfile summary:")
print(df_final.groupby('profile')[['mu', 'sigma', 'tau', 'total_errors']].mean().round(3))

# --- Kruskal-Wallis: errors by profile ---
groups = [df_final[df_final['profile'] == i]['total_errors'] for i in range(BEST_N)]
h_stat, p_kw = st.kruskal(*groups)
n_total = len(df_final)
epsilon_sq = h_stat / ((n_total ** 2 - 1) / (n_total + 1))
print(f"\nKruskal-Wallis: H={h_stat:.4f}, p={p_kw:.4e}, ε²={epsilon_sq:.4f}")

# --- Post-hoc Mann-Whitney with FDR ---
pairs = list(combinations(sorted(df_final['profile'].unique()), 2))
p_values, statistics = [], []
for p1, p2 in pairs:
    stat, p = st.mannwhitneyu(df_final[df_final['profile'] == p1]['total_errors'],
                               df_final[df_final['profile'] == p2]['total_errors'],
                               alternative='two-sided')
    statistics.append(stat)
    p_values.append(p)

_, pvals_corr, _, _ = multipletests(p_values, alpha=0.05, method='fdr_bh')
df_posthoc = pd.DataFrame({
    'Comparison': [f'Profile {p1} vs {p2}' for p1, p2 in pairs],
    'Statistic': statistics,
    'p-value (FDR)': pvals_corr
})
print("\nPost-hoc Mann-Whitney U (FDR corrected):")
print(df_posthoc.to_string(index=False))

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