# ─────────────────────────────────────────────────────────────────────────────
#                                 LIBRARIES
# ─────────────────────────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────────────────────
#                          PLOT STYLE
# ─────────────────────────────────────────────────────────────────────────────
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
set1_colors = sns.color_palette("Set1")

# ─────────────────────────────────────────────────────────────────────────────
#                      EXPONNORM TRUNCATED
# ─────────────────────────────────────────────────────────────────────────────
class exponnorm_trunc_gen(st.rv_continuous):
    def __init__(self, a=0, b=2500, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.a, self.b = a, b

    def _get_consts(self, K, mu, sigma):
        f_a = st.exponnorm.cdf(self.a, K, loc=mu, scale=sigma)
        f_b = st.exponnorm.cdf(self.b, K, loc=mu, scale=sigma)
        diff = f_b - f_a
        return f_a, f_b, np.where(diff == 0, 1e-10, diff)

    def _pdf(self, x, K, mu, sigma):
        f_a, f_b, diff = self._get_consts(K, mu, sigma)
        return st.exponnorm.pdf(x, K, loc=mu, scale=sigma) / diff

    def _cdf(self, x, K, mu, sigma):
        f_a, f_b, diff = self._get_consts(K, mu, sigma)
        return np.clip((st.exponnorm.cdf(x, K, loc=mu, scale=sigma) - f_a) / diff, 0, 1)
    
    def _ppf(self, q, K, mu, sigma):
        f_a, f_b, diff = self._get_consts(K, mu, sigma)
        
        q_untrunc = f_a + q * diff
        
        return np.clip(st.exponnorm.ppf(q_untrunc, K, loc=mu, scale=sigma), 
                      self.a, self.b)
    
    def _get_support(self, *args, **kwargs):
        return self.a, self.b
    
    def _argcheck(self, K, mu, sigma):
        return (K > 0) & (sigma > 0)
    
    def neg_log_likelihood(self, params, data):
        K, mu, sigma = params
        if K <= 0 or sigma <= 0:
            return np.inf
        
        pdf_vals = self.pdf(data, K, mu, sigma)

        return -np.sum(np.log(np.clip(pdf_vals, 1e-300, None)))

    def fit(self, data):
        init = [1, np.mean(data), np.std(data)]
        res = opt.minimize(self.neg_log_likelihood, init, method='Nelder-Mead',
                           args=(data,),
                           bounds=[(1e-6, None), (None, None), (1e-6, None)])
        if not res.success: raise RuntimeError(res.message)
        return res.x

exponnorm_trunc = exponnorm_trunc_gen(name='exponnorm_trunc')

# ─────────────────────────────────────────────────────────────────────────────
#                        CARGA Y PREPROCESAMIENTO
# ─────────────────────────────────────────────────────────────────────────────
path = r'C:\Users\gonza\Documents\rt_analysis\datos_limpios.csv'
df = pd.read_csv(path, index_col='id')

df_rt = df[df['rt'] > 0].copy()


df['is_error'] = df['rt'] < 0
df['success'] = (~df['is_error']).astype(int)
df['stimulus'] = df.groupby('id').cumcount()

errors_by_child = df[df['is_error']].groupby('id')['is_error'].count()
all_ids = df.index.unique()
errors_by_child = errors_by_child.reindex(all_ids, fill_value=0)
# errors_by_child = errors_by_child[errors_by_child < 25]

df_matrix = df.reset_index().pivot(index='id', columns='stimulus', values='success')

# ─────────────────────────────────────────────────────────────────────────────
#                BETA-BINOMIAL FIT
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> Error distribution")

counts, bins = np.histogram(errors_by_child,
                            bins=np.arange(0, np.max(errors_by_child)+2))
vals = bins[:-1]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
sns.barplot(
    x=vals, 
    y=counts, 
    color=set1_colors[1], 
    edgecolor='black', 
    ax=ax1,
    zorder=3
)
ax1.set_xticks(np.arange(0, len(vals), 4))
ax1.set_xticklabels(np.arange(0, len(vals), 4))
ax1.set_xlabel('Number of errors')
ax1.set_ylabel('Frequency')

sns.boxplot(
    x=errors_by_child, 
    ax=ax2, 
    color=set1_colors[1],
    width=0.4,
    medianprops={"color": "black", "linewidth": 2}
)

ax2.set_xlabel('Number of errors')
plt.tight_layout()
plt.savefig(os.path.join(os.getcwd(), 'error_dist.pdf'),
              format='pdf', bbox_inches='tight', pad_inches=0)
plt.close()

# Beta-Binomial
errors_filter = errors_by_child[errors_by_child<20]
n_trials = 166
bounds = [(n_trials, n_trials),(1e-6, 1e3), (1e-6, 1e3)]
params_bb = st.fit(st.betabinom, errors_filter, bounds=bounds)
n_bb, a_bb, b_bb, loc_bb = params_bb.params
n_bb = int(n_bb)

obs_counts, bins = np.histogram(errors_filter, bins=np.arange(0, np.max(errors_filter)+2))
vals = bins[:-1]
N = len(errors_filter)
pmf_fit = st.betabinom.pmf(vals, n_bb, a_bb, b_bb, loc=0)
exp_counts = pmf_fit * N

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
ax1.set_axisbelow(True)
ax1.grid(axis='y', linestyle='--', color='lightgray', alpha=0.7, zorder=0)
ax1.bar(vals, obs_counts, width=0.8, alpha=1, color=set1_colors[1], 
        edgecolor='k', label='Observed Data', zorder=1)
ax1.plot(vals, exp_counts, '.-', color=set1_colors[0], lw=2, markersize=10, 
         label='Beta-Binomial Fit', zorder=2)
ax1.set_xticks(np.arange(0, len(vals), 4))
ax1.set_xticklabels(np.arange(0, len(vals), 4))
ax1.set_yticks(np.arange(0, np.max(counts) + 1, 2))
ax1.set_xlabel('Number of errors')
ax1.set_ylabel('Frequency')
ax1.legend()
ax1.grid(axis='y', linestyle='--', alpha=0.3)
st.probplot(errors_filter, sparams=(n_bb, a_bb, b_bb, 0), dist=st.betabinom, 
            plot=ax2, rvalue=True)
ax2.get_lines()[0].set_color(set1_colors[1])
ax2.get_lines()[0].set_markerfacecolor('none')
ax2.get_lines()[1].set_color(set1_colors[0])
ax2.get_lines()[1].set_linewidth(2)
ax2.set_xticks(np.arange(0, len(vals) + 2, 2))
ax2.set_yticks(np.arange(0, np.max(counts) + 1, 2))
ax2.set_xlabel('Theoretical Quantiles')
ax2.set_ylabel('Observed Errors')
ax2.set_title('')
ax2.grid(linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(os.getcwd(), 'error_fit.pdf'),
               format='pdf', bbox_inches='tight', pad_inches=0)
plt.close()

mask = exp_counts > 0
chi2_obs = np.sum((obs_counts[mask] - exp_counts[mask])**2 / exp_counts[mask])
n_sim = 4900
chi2_sim = np.empty(n_sim)
for i in range(n_sim):
    sim_data = st.betabinom.rvs(n_bb, a_bb, b_bb, loc=0, size=N)
    sim_c, _ = np.histogram(sim_data, bins=bins)
    chi2_sim[i] = np.sum((sim_c[mask] - exp_counts[mask])**2 / exp_counts[mask])
p_value_mc = np.mean(chi2_sim >= chi2_obs)
print(f"    Chi2: {chi2_obs:.3f}, P-valor MC: {p_value_mc:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
#                LPA
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> LPA (RT)")

def estimate_params(group):
    try:
        k, mu, sigma = exponnorm_trunc.fit(group['rt'].values)
        return pd.Series({'mu': mu, 'sigma': sigma, 'tau': k * sigma})
    except:
        return pd.Series({'mu': np.nan, 'sigma': np.nan, 'tau': np.nan})

X_params = df_rt.groupby('id').apply(estimate_params).dropna()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_params)

bics = []
entropies = []
n_range = range(1, 7)
for n in n_range:
    gmm = GaussianMixture(n_components=n, covariance_type='full',
                          random_state=123, max_iter=1000, tol=1e-9)
    gmm.fit(X_scaled)
    bics.append(gmm.bic(X_scaled))
    probs = gmm.predict_proba(X_scaled)
    entropy_val = 1 + (np.sum(probs * np.log(probs + 1e-12)) / (X_scaled.shape[0] * np.log(n)))
    entropies.append(entropy_val)

plt.figure(figsize=(10, 6))
plt.plot(n_range, bics, marker='o', linestyle='-', color=set1_colors[1], lw=2)
plt.xlabel('Number of Profiles')
plt.ylabel('BIC Value')
plt.xticks(n_range)
plt.savefig(os.path.join(os.getcwd(), 'bics.pdf'),
               format='pdf', bbox_inches='tight', pad_inches=0)
plt.close()

best_n = 3
lpa = GaussianMixture(n_components=best_n, covariance_type='full',
                      random_state=123, max_iter=1000, tol=1e-9).fit(X_scaled)
X_params['profile'] = lpa.predict(X_scaled)

X_scaled_df = pd.DataFrame(X_scaled, columns=[r'$\mu$', r'$\sigma$', r'$\tau$'], index=X_params.index)
X_scaled_df['profile'] = X_params['profile']
df_melt = X_scaled_df.melt(id_vars='profile', var_name='Parameter', value_name='Z-score')
counts = X_params['profile'].value_counts(normalize=True) * 100
legend_labels = {i: f'Profile {i} ({counts[i]:.1f}%)' for i in range(best_n)}

results_list = []
for p in range(best_n):
    data = X_params[X_params['profile'] == p].drop('profile', axis=1)
    for par in ['mu', 'sigma', 'tau']:
        stat, pvalue = st.shapiro(data[par])
        results_list.append({
            'Profile': p, 'Parameter': par,
            'Statistic': stat,
            'p-value': pvalue
        })
print(pd.DataFrame(results_list))


g = sns.catplot(
    data=df_melt, x='profile', y='Z-score', col='Parameter',
    kind='box', palette='Set1', height=5, aspect=0.7,
    showfliers=False, linewidth=1.2, width=0.6,
    medianprops={'color': 'black', 'linewidth': 1.5}
)
g.set_titles("{col_name}")
g.set_axis_labels("", "Z-score")
for ax in g.axes.flat:
    ax.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.3)
legend_elements = [Line2D([0], [0], color=set1_colors[i], lw=4, label=legend_labels[i]) for i in range(best_n)]
g.fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=best_n, frameon=False)
plt.subplots_adjust(bottom=0.15)
plt.show()
plt.savefig(os.path.join(os.getcwd(), 'param_profiles.pdf'),
               format='pdf', bbox_inches='tight', pad_inches=0)
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
#                ANÁLISIS 3: ALEATORIEDAD Y DIFICULTAD
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> Runs test")

runs_results = []
runs_statistics = []
for idx, row in df_matrix.iterrows():
    row_clean = row.dropna()
    if len(np.unique(row_clean)) < 2:
        runs_results.append({'id': idx, 'p_value': np.nan, 'statistic':np.nan})
    else:
        z, p = runstest_1samp(row_clean, cutoff=0.5)
        runs_results.append({'id': idx, 'p_value': p, 'statistic':z})

df_runs = pd.DataFrame(runs_results).set_index('id')
mask_valid = df_runs['p_value'].notna()
reject, pvals_corr, _, _ = multipletests(df_runs.loc[mask_valid, 'p_value'], alpha=0.05, method='fdr_bh')
df_runs.loc[mask_valid, 'p_value_adj'] = pvals_corr
df_runs['conclusion'] = 'Constant'
df_runs.loc[mask_valid, 'conclusion'] = np.where(reject, 'Non-random', 'Random')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
p_vals = df_runs['p_value_adj'].dropna()
sns.ecdfplot(p_vals, color=set1_colors[1], lw=2, ax=ax1)
ax1.axvline(0.05, color=set1_colors[0], linestyle='--', alpha=0.5)
ax1.set_xlabel('Adjusted p-value')
ax1.set_ylabel('Cumulative proportion')
ax1.set_xticks([])

summary = df_runs['conclusion'].value_counts()
order = ['Random', 'Non-random', 'Constant']
counts_bar = [summary.get(cat, 0) for cat in order]
bars = ax2.bar(order, counts_bar, color=set1_colors[1], alpha=1,
               edgecolor='black', zorder=3)
ax2.set_ylabel('Number of Individuals')
for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
             f'{int(height)}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig(os.path.join(os.getcwd(), 'runs.pdf'),
               format='pdf', bbox_inches='tight', pad_inches=0)
plt.close()

matrix_clean = df_matrix.dropna(axis=1)
item_diff = 1 - matrix_clean.mean(axis=0)

plt.figure(figsize=(10, 6))
plt.scatter(range(len(item_diff)), item_diff, color=set1_colors[1], s=40, edgecolor='k', label='Item Difficulty')
plt.axhline(item_diff.mean(), color=set1_colors[0], linestyle='--', lw=2, label='Global Mean')
plt.xlabel('Stimulus Order')
plt.ylabel('Error proportion')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(os.getcwd(), 'itemmap.pdf'),
               format='pdf', bbox_inches='tight', pad_inches=0)
plt.close()

res_cochran = cochrans_q(matrix_clean)
eta_sq = res_cochran.statistic / (matrix_clean.shape[0] * (matrix_clean.shape[1] - 1))
print(f"    Cochran's Q: {res_cochran.statistic:.2f}, p-val: {res_cochran.pvalue:.4e}, Eta^2: {eta_sq:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
#                 Final comparative
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> Final comparative")

df_final = X_params.copy()
df_final['total_errors'] = errors_by_child
df_final = df_final.join(df_runs[['conclusion']])

print("\nCorrelaciones (Kendall):")
print(df_final[['mu','sigma','tau','total_errors']].corr(method='kendall'))

profile_analysis = df_final.groupby('profile').agg({
    'mu': 'mean',
    'tau': 'mean',
    'sigma': 'mean',
    'total_errors': 'mean'
}).round(3)

print("\nResumen por perfil latente:")
print(profile_analysis)

# Errores vs Perfiles RT
groups = [df_final[df_final['profile'] == i]['total_errors'] for i in range(best_n)]
h_stat, p_kw = st.kruskal(*groups)
n_total = len(df_final)
epsilon_sq = h_stat / ((n_total**2 - 1) / (n_total + 1))
print(f"Resultados Globales:")
print(f"  Estadístico H: {h_stat:.4f}")
print(f"  p-valor: {p_kw:.4e}")
print(f"  Tamaño del efecto (epsilon^2): {epsilon_sq:.4f}")

plt.figure(figsize=(10, 6))
sns.boxplot(data=df_final, x='profile', y='total_errors', palette='Set1', showfliers=False)
#sns.stripplot(data=df_final, x='profile', y='total_errors', color='black', alpha=0.3, jitter=True)
plt.xlabel('Profile')
plt.ylabel('Total Errors')
plt.show()

profiles = sorted(df_final['profile'].unique())
pairs = list(combinations(profiles, 2))

p_values = []
statistics = []
comparison_names = []

for p1, p2 in pairs:
    group1 = df_final[df_final['profile'] == p1]['total_errors']
    group2 = df_final[df_final['profile'] == p2]['total_errors']
    
    stat, p = st.mannwhitneyu(group1, group2, alternative='two-sided')
    p_values.append(p)
    statistics.append(stat)
    comparison_names.append(f'Profile {p1} vs {p2}')

reject, pvals_corr, _, _ = multipletests(p_values, alpha=0.05, method='fdr_bh')

df_posthoc = pd.DataFrame({
    'Comparison': comparison_names,
    'Statistic': statistics,
    'p-value adj (FDR)': pvals_corr
})

print("\n>>> Post-hoc Analysis: Mann-Whitney U with FDR Correction")
print(df_posthoc.to_string(index=False))

# Rachas vs Perfiles RT
contingency = pd.crosstab(df_final['profile'], df_final['conclusion'])
print("\nTabla de contingencia: Perfiles vs. Aleatoriedad")
print(contingency)
chi2, p, dof, expected = st.chi2_contingency(contingency)

n = contingency.sum().sum()
phi2 = chi2 / n
r, k = contingency.shape
phi2_corr = max(0, phi2 - ((k-1)*(r-1))/(n-1))
r_corr = r - ((r-1)**2)/(n-1)
k_corr = k - ((k-1)**2)/(n-1)
v_cramer = np.sqrt(phi2_corr / min((k_corr-1), (r_corr-1)))

print(f"\nResultados del Test de Chi-cuadrado:")
print(f"  Estadístico Chi2: {chi2:.4f}")
print(f"  Grados de libertad: {dof}")
print(f"  p-valor: {p:.4f}")
print(f"  Tamaño del efecto (V de Cramer): {v_cramer:.4f}")


# 5. Guardar resultados integrados
# df_final.to_csv(r'C:\Users\gonza\Documents\rt_analysis\resultados_integrados.csv')
print("\n>>> Análisis de integración finalizado.")