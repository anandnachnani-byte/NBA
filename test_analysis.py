"""
Anand Nachnani
CSE 163 Final Project: Overreaction on the Court?

Tests for analysis.py. Each test builds a small table whose correct
answer is known by construction or by hand, so a passing assert means
the statistics code does what the report says it does.
Run with: python test_analysis.py
"""
import math

import numpy as np
import pandas as pd

import analysis


def fake_runs(slope, n_games=60, per_game=4, noise=0.05, seed=1):
    """
    Runs where market_reaction = slope * fair_reaction plus small noise,
    spread over n_games games, with the context columns analysis needs.
    """
    rng = np.random.default_rng(seed)
    n = n_games * per_game
    fair = rng.uniform(0.2, 2.0, n)
    return pd.DataFrame({
        'game_id': np.repeat([f'g{i:03d}' for i in range(n_games)],
                             per_game),
        'fair_reaction': fair,
        'market_reaction': slope * fair + rng.normal(0, noise, n),
        'drift': rng.normal(0, 0.1, n),
        'run_pts': rng.integers(8, 15, n),
        'sec_remaining': rng.uniform(0, 2880, n),
        'quarter': np.tile(['Q1', 'Q2', 'Q3', 'OT'], n // 4),
        'runner_role': rng.choice(['favorite', 'underdog'], n),
        'volume_tercile': rng.choice(['low', 'mid', 'high'], n),
    })


def test_prepare_runs():
    """Overtime runs join Q4, missing reactions drop, z is computed."""
    runs = fake_runs(1.0, n_games=2, per_game=4)
    runs.loc[0, 'market_reaction'] = np.nan
    out = analysis.prepare_runs(runs)
    assert len(out) == 7
    assert 'OT' not in set(out['quarter']) and 'Q4' in set(out['quarter'])
    row = out.iloc[0]
    assert math.isclose(row['z'],
                        row['run_pts'] / math.sqrt(row['sec_remaining'] + 1))


def test_question1_recovers_slope():
    """
    With a true slope of 1 the clustered test does not reject; with a
    true slope of 0.5 it rejects slope = 1 and the CI covers 0.5.
    """
    rational = analysis.question1(analysis.prepare_runs(fake_runs(1.0)))
    assert abs(rational['ols']['est'] - 1) < 0.02
    assert rational['ols']['lo'] < 1 < rational['ols']['hi']
    damped = analysis.question1(analysis.prepare_runs(fake_runs(0.5)))
    assert damped['ols']['lo'] < 0.5 < damped['ols']['hi']
    assert damped['ols']['p'] < 0.001
    assert damped['n_games'] == 60


def test_iv_slope_by_hand():
    """cov(z, y) / cov(z, x) on a 3-row table worked out by hand."""
    df = pd.DataFrame({'z': [0, 1, 2], 'fair_reaction': [1, 2, 4],
                       'market_reaction': [2, 3, 7]})
    # z - mean(z) = -1, 0, 1, so the slope is (7 - 2) / (4 - 1).
    assert math.isclose(analysis.iv_slope(df), 5 / 3)


def test_game_bootstrap():
    """
    Resampling keeps whole games together: with one row per game and a
    constant value the statistic never changes, and two frames are
    resampled with the same games.
    """
    a = pd.DataFrame({'game_id': ['a', 'b', 'c'], 'x': [5.0, 5.0, 5.0]})
    boot = analysis.game_bootstrap([a], lambda f: f['x'].mean(), n_boot=50)
    assert len(boot) == 50 and np.all(boot == 5.0)
    b = pd.DataFrame({'game_id': ['a', 'b', 'c'], 'x': [1.0, 2.0, 3.0]})
    same = analysis.game_bootstrap(
        [b, b], lambda f, g: f['x'].sum() - g['x'].sum(), n_boot=50)
    assert np.all(same == 0)
    again = analysis.game_bootstrap([b], lambda f: f['x'].mean(),
                                    n_boot=50)
    assert np.array_equal(again, analysis.game_bootstrap(
        [b], lambda f: f['x'].mean(), n_boot=50))


def test_question2_detects_shift():
    """A 0.2 log-odds shift in run drift shows up with a tight CI."""
    runs = fake_runs(1.0)
    runs['drift'] = runs['drift'] + 0.2
    placebo = fake_runs(1.0, seed=2)[['game_id', 'drift']]
    q2 = analysis.question2(runs, placebo)
    assert q2['lo'] < q2['est'] < q2['hi']
    assert 0.15 < q2['est'] < 0.25 and q2['p'] < 0.01


def test_question3_groups():
    """Every context group gets a slope near the true slope of 0.8."""
    summary, terms, groups = analysis.question3(
        analysis.prepare_runs(fake_runs(0.8)))
    assert summary['wald_df'] == len(terms) == 6
    assert summary['wald_p'] > 0.01
    assert set(groups['group']) == {'Q1', 'Q2', 'Q3', 'Q4', 'favorite',
                                    'underdog', 'low', 'mid', 'high'}
    assert (groups['slope'] - 0.8).abs().max() < 0.05


def test_net_return_by_hand():
    """
    Buying at 0.40 and selling at 0.50: 25% before costs. With a
    2 cent spread you pay 0.41 and get 0.49, so 0.49 / 0.41 - 1.
    """
    assert math.isclose(analysis.net_return(0.40, 0.50, 0.0), 0.25)
    assert math.isclose(analysis.net_return(0.40, 0.50, 0.02),
                        0.49 / 0.41 - 1)


def test_question4_filters_and_costs():
    """Entry prices outside 0.05-0.95 drop; spreads lower the return."""
    runs = pd.DataFrame({
        'game_id': ['a', 'b', 'c', 'd'],
        'entry_price': [0.40, 0.50, 0.02, 0.97],
        'fade_return': [0.25, -0.10, 3.0, 0.01]})
    q4 = analysis.question4(runs)
    assert (q4['n_trades'] == 2).all()
    assert math.isclose(q4['mean_net'].iloc[0], (0.25 - 0.10) / 2)
    assert q4['mean_net'].is_monotonic_decreasing


def main():
    tests = [test_prepare_runs, test_question1_recovers_slope,
             test_iv_slope_by_hand, test_game_bootstrap,
             test_question2_detects_shift, test_question3_groups,
             test_net_return_by_hand, test_question4_filters_and_costs]
    for test in tests:
        test()
        print('passed', test.__name__)
    print('All tests passed!')


if __name__ == '__main__':
    main()
