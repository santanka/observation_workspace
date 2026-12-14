"""Conditional block resampling from the saved Phase 1-B objective."""
from functools import lru_cache
from itertools import combinations
from math import comb, factorial

import numpy as np
import xarray as xr

from .arase_performance import measure, timed


@lru_cache(maxsize=8)
@timed('epsilon_multiplicity_enumeration')
def block_weights(n, seed=42, trials=2000):
    if comb(2*n-1, n-1) > 100_000:
        counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=trials)
        return counts, np.full(trials, 1/trials), 'monte_carlo'
    counts = np.array([np.diff((-1,*cuts,2*n-1))-1
                       for cuts in combinations(range(2*n-1),n-1)])
    probability = np.array([factorial(n)/np.prod([factorial(int(k)) for k in row])/n**n
                            for row in counts])
    return counts, probability, 'exact_multinomial'


def estimates(grid, squares, counts, expected, weights, minimum):
    n = weights @ counts.T
    ss = weights @ squares.T
    required = weights @ expected
    valid = (n == required[:,None]) & (n >= minimum) & np.isfinite(ss)
    rmse = np.sqrt(np.divide(ss,n,out=np.full_like(ss,np.inf),where=valid))
    i = rmse.argmin(axis=1)
    score = rmse[np.arange(len(i)),i]
    return np.where(np.isfinite(score),grid[i],np.nan), score, required, rmse


def weighted_percentile(values, weight, quantiles):
    keep = np.isfinite(values) & (weight>0)
    if not keep.any():
        return np.full(len(quantiles), np.nan)
    order = np.argsort(values[keep])
    v, p = values[keep][order], weight[keep][order]
    cdf = np.cumsum(p)/p.sum()
    return v[np.minimum(np.searchsorted(cdf,quantiles),len(v)-1)]


@timed('epsilon_objective_and_resampling')
def evaluate(profile, original, fit_count, minimum, upper):
    present = profile.block_valid_count.notnull().all('block').values
    grid = profile.profile_epsilon.values[present]
    if not grid.size:
        return None
    squares = profile.block_residual_squares.values[present]
    counts = profile.block_valid_count.values[present]
    expected = counts[np.argmin(abs(grid-original))] if np.isfinite(original) else counts.max(axis=0)
    if np.isfinite(original) and (original not in grid or expected.sum() != fit_count):
        raise ValueError('Saved optimum or its native block support is missing')
    n = len(expected)
    weights, probability, method = block_weights(n)
    with measure('epsilon_exact_bootstrap'):
        fit, score, support, _ = estimates(grid,squares,counts,expected,weights,minimum)
    full_fit, _, _, objective = estimates(grid,squares,counts,expected,np.ones((1,n)),minimum)
    loo_weights = np.ones((n,n))-np.eye(n)
    with measure('epsilon_leave_one_block_out'):
        loo, _, loo_count, _ = estimates(grid,squares,counts,expected,loo_weights,minimum)
    loo[expected==0] = np.nan
    keep = np.isfinite(fit)
    quantiles = [.025,.16,.5,.84,.975]
    pct = weighted_percentile(fit,probability,quantiles)
    mc, _, _, _ = estimates(grid,squares,counts,expected,
        np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=2000),minimum)
    return xr.Dataset(dict(
        original_epsilon=original, grid_optimum=full_fit[0], original_bin_count=fit_count,
        nominal_blocks=n, contributing_blocks=int(np.count_nonzero(expected)),
        low_block_support=np.count_nonzero(expected)<3,
        valid_probability=probability[keep].sum(), invalid_probability=probability[~keep].sum(),
        zero_probability=probability[fit==0].sum(), upper_probability=probability[fit==upper].sum(),
        bootstrap_epsilon=('percentile',pct),
        monte_carlo_epsilon=('percentile',weighted_percentile(mc,np.ones(len(mc)),quantiles)),
        bootstrap_log_width=np.log10(pct[3]/pct[1]) if pct[1]>0 else np.nan,
        bootstrap_solution=('draw',fit), bootstrap_valid=('draw',keep), bootstrap_rmse=('draw',score),
        bootstrap_support=('draw',support), probability=('draw',probability),
        multiplicity=(('draw','block'),weights), block_input_bins=('block',expected),
        loo_epsilon=('block',loo), loo_input_bins=('block',loo_count),
        loo_upper_boundary=('block',loo==upper), loo_zero_boundary=('block',loo==0),
        loo_failed=('block',(expected>0)&~np.isfinite(loo)),
        loo_min=np.nanmin(loo) if np.isfinite(loo).any() else np.nan,
        loo_max=np.nanmax(loo) if np.isfinite(loo).any() else np.nan,
        objective=('trial_epsilon',objective[0]), bootstrap_method=method),
        coords={'percentile':np.array(quantiles)*100,'trial_epsilon':grid,
                'block':np.arange(n),'block_start_sec':('block',10*np.arange(n)),
                'block_end_sec':('block',10*(1+np.arange(n)))})
