# =============================================================================
#   JOINT MODEL AND ATYPICAL PARTICIPANTS (Section 2.4)
#   eta_i = (lambda_i, delta_i), lambda_i = (log M_i, log D_i, omega_i), delta_i = logit p_i
#   Population:   eta_i ~ N_4(nu, Sigma)
#   Observation:  lambda_hat_i = lambda_i + eps_i, eps_i ~ N_3(0, S_i);  k_i | delta_i ~ Bin(n, expit delta_i)
#   1. Maximum likelihood: f(lambda_hat_i) P(k_i | lambda_hat_i), with lambda_hat_i ~ N_3(nu_L, Sigma_LL + S_i)
#      and delta_i | lambda_hat_i ~ N(g_i, v_i); Gauss-Hermite quadrature (100 nodes); Cholesky
#      parametrisation of Sigma.
#   2. Normality: Shapiro-Wilk for each coordinate (z_ij for the latencies, randomised quantile
#      residuals of the marginal logit-normal-Binomial for the errors) and Henze-Zirkler for the
#      vectors y_i (Cholesky of Sigma_LL + S_i for the latencies, randomised quantile residuals of
#      k_i given lambda_hat_i for the errors); median p-values over the draws of the residuals;
#      Benjamini-Hochberg across the five tests.
#   3. Atypicality: Delta2_i = ||y_i||^2, q_i = mean over draws of F_chi2_4(Delta2_i); Anderson-Darling
#      test of F_chi2_4(Delta2_i) against the uniform distribution (Monte Carlo null).
#   4. Principal components of the correlation matrix R of Sigma; scores of each participant
#      (delta_i estimated by the empirical logit); normality of the scores as in the joint test.
#   Input: representation.csv (from the latency block).
#   5. Nonparametric bootstrap (participants resampled with replacement, model refitted):
#      95% percentile confidence intervals for the means, standard deviations and correlations.
#   Output: joint_mean.csv, joint_sigma.csv, joint_pca.csv, atypicality.csv, joint_bootstrap.csv.
# =============================================================================
import os
import numpy as np
import pandas as pd
import scipy.stats as st
import scipy.optimize as opt
import scipy.special as sc
from numpy.polynomial.hermite import hermgauss
import pingouin as pg
from joblib import Parallel, delayed

os.chdir(r'C:\Users\gonza\Documents\rt_analysis')
N_TRIALS = 166
N_GH = 100                 # Gauss-Hermite nodes
N_DRAWS = 200              # draws of the randomised quantile residuals
N_MC = 9_999               # Monte Carlo samples of the null distribution of the Anderson-Darling statistic
N_SHOW = 12                # most atypical participants listed
N_BOOT = 1_000             # bootstrap replicates (resampling participants) for confidence intervals
N_JOBS = -1                # parallel workers for the bootstrap (threads)
SEED = 123
rng = np.random.default_rng(SEED)

LAT = ['log_M', 'log_D', 'omega']
NAMES = LAT + ['logit_p']
PCS = ['PC1', 'PC2', 'PC3', 'PC4']
rep = pd.read_csv('representation.csv', index_col='id')
ids = rep.index
N = len(ids)
X = rep[LAT].values
S = np.empty((N, 3, 3))
for a in range(3):
    for b in range(a, 3):
        S[:, a, b] = S[:, b, a] = rep[f'S_{LAT[a]}_{LAT[b]}'].values
k = rep['errors'].values.astype(int)
GH_X, GH_W = hermgauss(N_GH)
GH_W = GH_W / np.sqrt(np.pi)
print(f"Participants: {N}")


# =============================================================================
#   1. MAXIMUM LIKELIHOOD
# =============================================================================
def unpack(par):
    L = np.zeros((4, 4))
    L[np.tril_indices(4)] = par[4:]
    L[np.diag_indices(4)] = np.exp(np.diag(L))
    return par[:4], L @ L.T


def pack(nu, Sig):
    L = np.linalg.cholesky(Sig)
    L[np.diag_indices(4)] = np.log(np.diag(L))
    return np.concatenate([nu, L[np.tril_indices(4)]])


def conditional(nu, Sig, X, S):
    """Mean g_i and variance v_i of delta_i given lambda_hat_i."""
    A = Sig[:3, :3] + S
    B = np.linalg.solve(A, np.broadcast_to(Sig[:3, 3], (len(X), 3))[..., None])[..., 0]
    g = nu[3] + np.einsum('ij,ij->i', B, X - nu[:3])
    return g, np.maximum(Sig[3, 3] - B @ Sig[:3, 3], 1e-12)


def log_lnb(g, v, k):
    """log P(k_i) under the logit-normal-Binomial distribution with mean g and variance v (Gauss-Hermite)."""
    x = g[:, None] + np.sqrt(2 * v)[:, None] * GH_X[None, :]
    log_c = sc.gammaln(N_TRIALS + 1) - sc.gammaln(k + 1) - sc.gammaln(N_TRIALS - k + 1)
    return log_c + sc.logsumexp(k[:, None] * sc.log_expit(x) + (N_TRIALS - k)[:, None] * sc.log_expit(-x),
                                b=GH_W[None, :], axis=1)


def loglik(par, X, S, k):
    nu, Sig = unpack(par)
    C = np.linalg.cholesky(Sig[:3, :3] + S)
    r = np.linalg.solve(C, (X - nu[:3])[..., None])[..., 0]
    ll_lat = st.norm.logpdf(r).sum() - np.log(np.diagonal(C, axis1=1, axis2=2)).sum()
    return ll_lat + log_lnb(*conditional(nu, Sig, X, S), k).sum()


def fit(X, S, k, start):
    res = opt.minimize(lambda p: -loglik(p, X, S, k), start, method='L-BFGS-B', options=dict(maxiter=10_000))
    return res


# The latency coordinates are standardised for the optimisation (an affine change of
# variables, which does not change the model) and the estimates are transformed back.
a, b = X.mean(axis=0), X.std(axis=0)
Xs, Ss = (X - a) / b, S / np.outer(b, b)
elogit = np.log((k + 0.5) / (N_TRIALS - k + 0.5))
start = np.column_stack([Xs, elogit])
res = fit(Xs, Ss, k, pack(start.mean(axis=0), np.cov(start, rowvar=False)))
nu_s, Sig_s = unpack(res.x)
scale = np.append(b, 1.0)
nu = np.append(a, 0.0) + scale * nu_s
Sig = Sig_s * np.outer(scale, scale)
sd = np.sqrt(np.diag(Sig))
R = Sig / np.outer(sd, sd)

print(f"\n>>> 1. Joint model (converged: {res.success}; log-likelihood {-res.fun - N * np.log(b).sum():.3f})")
print(pd.DataFrame({'mean': nu, 'SD': sd}, index=NAMES).round(4).to_string())
print("Correlations:\n", pd.DataFrame(R, NAMES, NAMES).round(3).to_string())
pd.DataFrame({'nu': nu}, index=NAMES).to_csv('joint_mean.csv')
pd.DataFrame(Sig, NAMES, NAMES).to_csv('joint_sigma.csv')


# =============================================================================
#   2. NORMALITY
# =============================================================================
def rq_residuals(g, v):
    """Randomised quantile residuals of k_i under the logit-normal-Binomial (g_i, v_i); N_DRAWS x N."""
    P = sc.expit(g[:, None] + np.sqrt(2 * v)[:, None] * GH_X[None, :])
    below = st.binom.cdf(k[:, None] - 1, N_TRIALS, P) @ GH_W
    at = st.binom.pmf(k[:, None], N_TRIALS, P) @ GH_W
    return st.norm.ppf(np.clip(below + rng.uniform(size=(N_DRAWS, N)) * at, 1e-12, 1 - 1e-12))


# each coordinate separately
z_lat = (X - nu[:3]) / np.sqrt(np.diag(Sig)[:3] + np.diagonal(S, axis1=1, axis2=2))
z_err = rq_residuals(np.full(N, nu[3]), np.full(N, Sig[3, 3]))
p_marg = [st.shapiro(z_lat[:, j]).pvalue for j in range(3)] + [np.median([st.shapiro(z).pvalue for z in z_err])]

# jointly
C = np.linalg.cholesky(Sig[:3, :3] + S)
y_lat = np.linalg.solve(C, (X - nu[:3])[..., None])[..., 0]
y_err = rq_residuals(*conditional(nu, Sig, X, S))
Y = np.concatenate([np.broadcast_to(y_lat, (N_DRAWS, N, 3)), y_err[..., None]], axis=-1)
p_hz = np.median([pg.multivariate_normality(y).pval for y in Y])

tests = pd.DataFrame({'test': ['Shapiro-Wilk'] * 4 + ['Henze-Zirkler'], 'coordinate': NAMES + ['joint'],
                      'p': p_marg + [p_hz]})
tests['p_BH'] = st.false_discovery_control(tests['p'], method='bh')
print("\n>>> 2. Normality (median p over the draws for tests involving the residuals)")
print(tests.round(4).to_string(index=False))


# =============================================================================
#   3. ATYPICALITY
# =============================================================================
D2 = (Y ** 2).sum(axis=2)                                  # N_DRAWS x N
U = st.chi2.cdf(D2, 4)
q = U.mean(axis=0)
ad_null = st.goodness_of_fit(st.uniform, rng.uniform(size=N), known_params=dict(loc=0, scale=1),
                             statistic='ad', n_mc_samples=N_MC, rng=rng).null_distribution


def ad_pvalue(u):
    a2 = st.goodness_of_fit(st.uniform, u, known_params=dict(loc=0, scale=1), statistic='ad',
                            n_mc_samples=1).statistic
    return (1 + (ad_null >= a2).sum()) / (N_MC + 1)


p_ad = np.median([ad_pvalue(u) for u in U])
print(f"\n>>> 3. Atypicality: Anderson-Darling of F_chi2_4(Delta2) vs uniform, median p = {p_ad:.4f}")
print(f"  Participants with q > 0.95: {(q > 0.95).sum()} | q > 0.99: {(q > 0.99).sum()} "
      f"(expected under the model: {0.05 * N:.1f} and {0.01 * N:.1f})")


# =============================================================================
#   4. PRINCIPAL COMPONENTS
# =============================================================================
val, vec = np.linalg.eigh(R)
val, vec = val[::-1], vec[:, ::-1]
vec = vec * np.sign(vec[np.abs(vec).argmax(axis=0), range(4)])     # largest loading positive
print("\n>>> 4. Principal components of R")
print("Eigenvalues:", np.round(val, 3), "| % of variation:", np.round(100 * val / val.sum(), 1))
print("Loadings:\n", pd.DataFrame(vec, NAMES, PCS).round(3).to_string())
pd.concat([pd.DataFrame(vec, NAMES, PCS),
           pd.DataFrame([val, 100 * val / val.sum()], ['eigenvalue', 'percent'], PCS)]).to_csv('joint_pca.csv')

# Scores: eta_hat_i = (lambda_hat_i, delta_hat_i), with delta_hat_i the empirical logit. Each score is
# standardised with its own variance under the model, a_k'(Sigma + S_tilde_i)a_k, where S_tilde_i
# extends S_i with the approximate variance of the empirical logit.
eta_hat = np.column_stack([X, elogit])
S_tilde = np.zeros((N, 4, 4))
S_tilde[:, :3, :3] = S
S_tilde[:, 3, 3] = 1 / (k + 0.5) + 1 / (N_TRIALS - k + 0.5)
A = vec / sd[:, None]
W = ((eta_hat - nu) @ A) / np.sqrt(np.einsum('ck,icd,dk->ik', A, Sig[None] + S_tilde, A))

p_sc = [st.shapiro(W[:, c]).pvalue for c in range(4)] + [pg.multivariate_normality(W).pval]
tests_sc = pd.DataFrame({'test': ['Shapiro-Wilk'] * 4 + ['Henze-Zirkler'], 'component': PCS + ['joint'],
                         'p': p_sc})
tests_sc['p_BH'] = st.false_discovery_control(tests_sc['p'], method='bh')
print("Normality of the scores:")
print(tests_sc.round(4).to_string(index=False))

# =============================================================================
#   5. BOOTSTRAP CONFIDENCE INTERVALS
#   Participants are resampled with replacement (with their lambda_hat_i, S_i and k_i) and the
#   model is refitted from the full-sample estimates. The correlation between log M and
#   log CV = log D - log M is derived from Sigma.
# =============================================================================
PAIRS = [(a_, b_) for a_ in range(4) for b_ in range(a_ + 1, 4)]
LABELS = ([f'mean {n}' for n in NAMES] + [f'SD {n}' for n in NAMES] +
          [f'corr {NAMES[a_]}-{NAMES[b_]}' for a_, b_ in PAIRS] + ['corr log_M-log_CV'])


def summary(nu_, Sig_):
    sd_ = np.sqrt(np.diag(Sig_))
    R_ = Sig_ / np.outer(sd_, sd_)
    var_cv = Sig_[1, 1] + Sig_[0, 0] - 2 * Sig_[0, 1]
    r_cv = (Sig_[0, 1] - Sig_[0, 0]) / np.sqrt(Sig_[0, 0] * var_cv)
    return np.concatenate([nu_, sd_, [R_[a_, b_] for a_, b_ in PAIRS], [r_cv]])


def one_replicate(seed):
    idx = np.random.default_rng(seed).integers(0, N, N)
    r = fit(Xs[idx], Ss[idx], k[idx], res.x)
    nu_b, Sig_b = unpack(r.x)
    return summary(np.append(a, 0.0) + scale * nu_b, Sig_b * np.outer(scale, scale)), r.success


print(f"\n>>> 5. Bootstrap ({N_BOOT} replicates); this takes several minutes")
boot = Parallel(n_jobs=N_JOBS, backend='threading', verbose=5)(
    delayed(one_replicate)(SEED + 1 + b_) for b_ in range(N_BOOT))
B = np.array([v for v, ok in boot])
conv = np.array([ok for v, ok in boot])
ci = pd.DataFrame({'estimate': summary(nu, Sig),
                   'CI_low': np.percentile(B[conv], 2.5, axis=0),
                   'CI_high': np.percentile(B[conv], 97.5, axis=0)}, index=LABELS)
print(f"  Converged replicates: {conv.sum()} / {N_BOOT}")
print(ci.round(3).to_string())
ci.to_csv('joint_bootstrap.csv')

# =============================================================================
#   6. ATYPICAL PARTICIPANTS AND OUTPUT
# =============================================================================
out = pd.DataFrame(eta_hat, index=ids, columns=NAMES[:3] + ['logit_p_empirical'])
out['errors'] = k
out['Delta2_median'] = np.median(D2, axis=0)
out['q'] = q
for c in range(4):
    out[f'score_{PCS[c]}'] = W[:, c]
out = out.sort_values('q', ascending=False)
out.round(4).to_csv('atypicality.csv')
print(f"\n>>> 6. The {N_SHOW} most atypical participants")
print(out.head(N_SHOW).round(3).to_string())
print("\nSaved: joint_mean.csv, joint_sigma.csv, joint_pca.csv, atypicality.csv, joint_bootstrap.csv")