"""
Anand Nachnani
CSE 163 Final Project: Overreaction on the Court?

Answers the four research questions on the runs table that eda.py
builds:
  Q1  Is the market's reaction to a run equal to the benchmark's?
      Clustered OLS of market on model reaction, H0: beta = 1, plus a
      trimmed fit and an instrumental-variable (IV) slope.
  Q2  Does the price drift after a run more than at random moments?
      Game bootstrap of mean run drift minus mean placebo drift.
  Q3  Does the reaction slope depend on the quarter, the runner's role
      or the market's volume? Clustered OLS with interactions and a
      joint Wald test.
  Q4  Does fading the run make money after the spread? One-sided game
      bootstrap of the mean net return at 0, 1 and 2 cent spreads.
Writes results/analysis_numbers.json, Markdown tables for the report
and figures 7-8. Run with: python analysis.py [--data data/sample]
"""
import argparse
import json
import os

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

import eda

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

N_BOOT = 2000
SEED = 163
TRIM = 0.01
SPREADS = (0.0, 0.01, 0.02)
ENTRY_RANGE = (0.05, 0.95)
SPLITS = (('quarter', ('Q1', 'Q2', 'Q3', 'Q4')),
          ('runner_role', ('favorite', 'underdog')),
          ('volume_tercile', ('low', 'mid', 'high')))


def prepare_runs(runs):
    """
    Keeps runs with both a market and a model reaction, merges the few
    overtime runs into Q4, and adds the instrument z = run points
    divided by sqrt(seconds left + 1).
    """
    d = runs.dropna(subset=['market_reaction', 'fair_reaction']).copy()
    d['quarter'] = d['quarter'].replace({'OT': 'Q4'})
    d['volume_tercile'] = d['volume_tercile'].astype(object)
    d['z'] = d['run_pts'] / np.sqrt(d['sec_remaining'] + 1)
    return d.reset_index(drop=True)


def clustered_ols(df, formula):
    """OLS with standard errors clustered by game."""
    groups = pd.factorize(df['game_id'])[0]
    return smf.ols(formula, data=df).fit(
        cov_type='cluster', cov_kwds={'groups': groups})


def coef_test(fit, name, null=1.0):
    """Estimate, clustered SE, 95% CI and two-sided p for H0: b = null."""
    b = float(fit.params[name])
    se = float(fit.bse[name])
    t = (b - null) / se
    return {'est': b, 'se': se, 'lo': b - 1.96 * se, 'hi': b + 1.96 * se,
            't': t, 'p': float(2 * stats.norm.sf(abs(t))),
            'n': int(fit.nobs)}


def iv_slope(df, z='z', x='fair_reaction', y='market_reaction'):
    """Simple IV slope cov(z, y) / cov(z, x)."""
    zc = df[z] - df[z].mean()
    return float((zc * df[y]).sum() / (zc * df[x]).sum())


def game_bootstrap(frames, stat, n_boot=N_BOOT, seed=SEED):
    """
    Resamples whole games with replacement and returns stat evaluated
    on each resample. frames is a list of DataFrames with a game_id
    column; every frame is resampled with the same games, so stat
    receives one resampled frame per input frame.
    """
    rng = np.random.default_rng(seed)
    frames = [f.reset_index(drop=True) for f in frames]
    games = sorted(set().union(*(set(f['game_id']) for f in frames)))
    index = [{g: np.asarray(ix) for g, ix in f.groupby('game_id')
              .indices.items()} for f in frames]
    empty = np.array([], dtype=int)
    out = []
    for _ in range(n_boot):
        draw = rng.choice(len(games), size=len(games), replace=True)
        picked = [games[i] for i in draw]
        samples = [f.iloc[np.concatenate([ix.get(g, empty)
                                          for g in picked])]
                   for f, ix in zip(frames, index)]
        out.append(stat(*samples))
    return np.array(out)


def boot_summary(est, boot):
    """95% percentile interval and two-sided p for H0: value = 0."""
    boot = boot[np.isfinite(boot)]
    return {'est': float(est), 'lo': float(np.percentile(boot, 2.5)),
            'hi': float(np.percentile(boot, 97.5)),
            'p': float(np.mean(np.abs(boot - est) >= abs(est)))}


def question1(runs):
    """Reaction coefficient: clustered OLS, trimmed OLS and IV."""
    fit = clustered_ols(runs, 'market_reaction ~ fair_reaction')
    cut_m = runs['market_reaction'].abs().quantile(1 - TRIM)
    cut_f = runs['fair_reaction'].abs().quantile(1 - TRIM)
    trimmed = runs[(runs['market_reaction'].abs() <= cut_m)
                   & (runs['fair_reaction'].abs() <= cut_f)]
    trim_fit = clustered_ols(trimmed, 'market_reaction ~ fair_reaction')
    iv_boot = game_bootstrap([runs], iv_slope)
    iv = boot_summary(iv_slope(runs), iv_boot)
    first_stage = clustered_ols(runs, 'fair_reaction ~ z')
    iv['first_stage_t'] = float(first_stage.tvalues['z'])
    iv['p_beta_1'] = float(np.mean(np.abs(iv_boot - iv['est'])
                                   >= abs(iv['est'] - 1)))
    return {'ols': coef_test(fit, 'fair_reaction'),
            'intercept': coef_test(fit, 'Intercept', null=0.0),
            'trimmed': coef_test(trim_fit, 'fair_reaction'),
            'iv': iv,
            'n_games': int(runs['game_id'].nunique()),
            'mean_market': float(runs['market_reaction'].mean()),
            'mean_model': float(runs['fair_reaction'].mean()),
            'resid_kurtosis': float(fit.resid.kurt())}


def question2(runs, placebo):
    """Mean drift after runs minus mean drift at placebo moments."""
    drift = runs.dropna(subset=['drift'])
    placebo = placebo.dropna(subset=['drift'])

    def diff(d, p):
        return d['drift'].mean() - p['drift'].mean()
    out = boot_summary(diff(drift, placebo),
                       game_bootstrap([drift, placebo], diff))
    out.update({'mean_runs': float(drift['drift'].mean()),
                'mean_placebo': float(placebo['drift'].mean()),
                'n_runs': int(len(drift)), 'n_placebo': int(len(placebo)),
                'share_positive': float((drift['drift'] > 0).mean())})
    return out


def question3(runs):
    """
    Interacts the model reaction with quarter, runner role and volume
    tercile. Returns the joint Wald test that every interaction is zero
    and a table of the slope in each group (clustered 95% CI).
    """
    d = runs.dropna(subset=['runner_role', 'volume_tercile'])
    formula = ('market_reaction ~ fair_reaction * ('
               'C(quarter, Treatment("Q1")) + C(runner_role) + '
               'C(volume_tercile, Treatment("low")))')
    fit = clustered_ols(d, formula)
    names = list(fit.params.index)
    inter = [i for i, n in enumerate(names)
             if n.startswith('fair_reaction:')]
    r = np.zeros((len(inter), len(names)))
    for row, col in enumerate(inter):
        r[row, col] = 1
    wald = fit.wald_test(r, scalar=True, use_f=False)
    terms = pd.DataFrame({
        'term': [names[i].replace('fair_reaction:', '') for i in inter],
        'est': fit.params.iloc[inter].values,
        'p': fit.pvalues.iloc[inter].values})
    rows = []
    for col, levels in SPLITS:
        for level in levels:
            group = d[d[col] == level]
            g_fit = clustered_ols(group, 'market_reaction ~ fair_reaction')
            test = coef_test(g_fit, 'fair_reaction')
            rows.append({'split': col, 'group': level, 'n_runs': len(group),
                         'slope': test['est'], 'lo': test['lo'],
                         'hi': test['hi'], 'p_beta_1': test['p'],
                         'mean_drift': group['drift'].mean()})
    return {'wald_chi2': float(np.squeeze(wald.statistic)),
            'wald_p': float(wald.pvalue), 'wald_df': len(inter),
            'n_runs': int(fit.nobs)}, terms, pd.DataFrame(rows)


def net_return(entry, exit_price, spread):
    """
    Return from buying at entry plus half the spread and selling at
    exit minus half the spread.
    """
    return (exit_price - spread / 2) / (entry + spread / 2) - 1


def question4(runs):
    """
    Mean net return of fading the run (buy the team that got run on at
    +2 min, sell at +10 min) for each spread, keeping entry prices in
    ENTRY_RANGE. One-sided bootstrap p for H0: mean <= 0.
    """
    d = runs.dropna(subset=['fade_return', 'entry_price'])
    d = d[d['entry_price'].between(*ENTRY_RANGE)].copy()
    d['exit_price'] = d['entry_price'] * (1 + d['fade_return'])
    rows = []
    for spread in SPREADS:
        d['net'] = net_return(d['entry_price'], d['exit_price'], spread)
        est = d['net'].mean()
        boot = game_bootstrap([d[['game_id', 'net']]],
                              lambda f: f['net'].mean())
        rows.append({'spread_cents': int(round(spread * 100)),
                     'n_trades': len(d), 'mean_net': est,
                     'lo': np.percentile(boot, 2.5),
                     'hi': np.percentile(boot, 97.5),
                     'p_one_sided': float(np.mean(boot - est >= est)),
                     'share_winning': float((d['net'] > 0).mean())})
    return pd.DataFrame(rows)


def plot_context(groups):
    """Figure 7: reaction slope by group with clustered 95% CIs."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    labels = [f'{r.group} ({r.n_runs})' for r in groups.itertuples()]
    y = np.arange(len(groups))[::-1]
    colors = {'quarter': '#2a6fdb', 'runner_role': '#e07b39',
              'volume_tercile': '#3a9d5d'}
    for split, part in groups.groupby('split', sort=False):
        ax.errorbar(part['slope'], y[part.index],
                    xerr=[part['slope'] - part['lo'],
                          part['hi'] - part['slope']],
                    fmt='o', color=colors[split], capsize=3,
                    label=split.replace('_', ' '))
    ax.axvline(1, color='black', ls='--', lw=1, label='rational (slope 1)')
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set(xlabel='Slope of market reaction on model reaction',
           title='Reaction slope by context (95% CI, clustered by game)')
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1))
    eda.save_fig(fig, 'fig7_context')


def plot_fade(q4, runs, placebo):
    """
    Figure 8: (a) drift after runs vs. placebo moments; (b) mean net
    return from fading runs by spread, with 95% bootstrap CIs.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.1))
    bins = np.linspace(-1, 1, 41)
    ax1.hist(placebo['drift'].clip(-1, 1), bins=bins, density=True,
             alpha=0.5, color='#888888', label='Placebo minutes')
    ax1.hist(runs['drift'].dropna().clip(-1, 1), bins=bins, density=True,
             alpha=0.5, color='#2a6fdb', label='After runs')
    ax1.set(title='(a) Drift from +2 to +10 min (clipped at 1)',
            xlabel='Market minus model change in log-odds',
            ylabel='Density')
    ax1.legend(fontsize=7)
    x = np.arange(len(q4))
    ax2.bar(x, q4['mean_net'] * 100, color='#c0392b', alpha=0.8)
    ax2.errorbar(x, q4['mean_net'] * 100,
                 yerr=[(q4['mean_net'] - q4['lo']) * 100,
                       (q4['hi'] - q4['mean_net']) * 100],
                 fmt='none', color='black', capsize=4)
    ax2.axhline(0, color='black', lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f'{c} cent' if c == 1 else f'{c} cents'
                         for c in q4['spread_cents']])
    ax2.set(title='(b) Mean return from fading a run (95% CI)',
            xlabel='Assumed bid-ask spread', ylabel='Net return (%)')
    eda.save_fig(fig, 'fig8_fade')


def fmt(x, digits=3):
    """Formats a number for the report tables."""
    return f'{x:.{digits}f}'


def fmt_p(p):
    """Formats a p-value, writing very small ones as < 0.001."""
    return '< 0.001' if p < 0.001 else f'{p:.3f}'


def write_tables(q1, q2, q3, terms, groups, q4):
    """Writes the Markdown tables that build_report.sh pastes in."""
    q1_rows = [
        ('OLS, all runs', q1['ols']),
        ('OLS, 1% trimmed', q1['trimmed']),
        ('IV (run size / sqrt time left)', q1['iv']),
    ]
    lines = ['| Estimator | slope | 95% CI | p (slope = 1) | runs |',
             '|---|---|---|---|---|']
    for name, r in q1_rows:
        p = r['p'] if 'se' in r else r['p_beta_1']
        n = r.get('n', q1['ols']['n'])
        lines.append(f"| {name} | {fmt(r['est'])} | [{fmt(r['lo'])}, "
                     f"{fmt(r['hi'])}] | {fmt_p(p)} | {n:,} |")
    with open(os.path.join(eda.RES_DIR, 'table_q1.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    lines = ['| Split | Group | Runs | Slope | 95% CI | Mean drift |',
             '|---|---|---|---|---|---|']
    for r in groups.itertuples():
        lines.append(f"| {r.split.replace('_', ' ')} | {r.group} | "
                     f"{r.n_runs:,} | {fmt(r.slope)} | [{fmt(r.lo)}, "
                     f"{fmt(r.hi)}] | {fmt(r.mean_drift)} |")
    with open(os.path.join(eda.RES_DIR, 'table_q3.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    lines = ['| Spread | Trades | Mean net return | 95% CI | '
             'p (H0: mean <= 0) | Share winning |',
             '|---|---|---|---|---|---|']
    for r in q4.itertuples():
        unit = 'cent' if r.spread_cents == 1 else 'cents'
        lines.append(f'| {r.spread_cents} {unit} | {r.n_trades:,} | '
                     f'{100 * r.mean_net:.2f}% | [{100 * r.lo:.2f}%, '
                     f'{100 * r.hi:.2f}%] | {fmt_p(r.p_one_sided)} | '
                     f'{100 * r.share_winning:.1f}% |')
    with open(os.path.join(eda.RES_DIR, 'table_q4.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=os.path.join('data', 'raw'))
    args = parser.parse_args()
    os.makedirs(eda.FIG_DIR, exist_ok=True)
    os.makedirs(eda.RES_DIR, exist_ok=True)

    tables = eda.build_tables(eda.load_data(args.data))
    minutes, _, brier = eda.fit_wp_model(tables['minutes'])
    all_runs = eda.run_reactions(tables['runs'], minutes)
    placebo = eda.placebo_drifts(minutes, all_runs)
    runs = prepare_runs(all_runs)

    q1 = question1(runs)
    q2 = question2(all_runs, placebo)
    q3, terms, groups = question3(runs)
    q4 = question4(all_runs)
    plot_context(groups)
    plot_fade(q4, all_runs, placebo)
    write_tables(q1, q2, q3, terms, groups, q4)
    groups.to_csv(os.path.join(eda.RES_DIR, 'q3_groups.csv'), index=False)
    terms.to_csv(os.path.join(eda.RES_DIR, 'q3_terms.csv'), index=False)
    q4.to_csv(os.path.join(eda.RES_DIR, 'q4_returns.csv'), index=False)
    numbers = {'q1': q1, 'q2': q2, 'q3': q3,
               'q4': q4.to_dict('records'), 'brier': brier}
    with open(os.path.join(eda.RES_DIR, 'analysis_numbers.json'),
              'w') as f:
        json.dump(numbers, f, indent=2, default=float)
    print(json.dumps(numbers, indent=2, default=float))
    print(terms.round(3).to_string(index=False))
    print(groups.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
