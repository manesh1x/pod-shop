import numpy as np
import pytest

from podshop.books import Books, net_of_fees, split
from podshop.fund import Costs, Pod, Stops, run, stats
from podshop.market import load
from podshop.pods import build, neutral_ranks
from podshop.report import summarize, write
from podshop.risk import Limits, betas, covariances, fit, value_at_risk, var_backtest, volatility


@pytest.fixture(scope="module")
def market():
    return load()


@pytest.fixture(scope="module")
def result(market):
    return run(market)


# --- Nothing sees the future --------------------------------------------------


def test_the_past_does_not_change_when_the_future_is_cut_off(market, result):
    """Run the fund on a shorter history. Every day it covers has to come out identical."""
    day = 3000
    short = run(market.until(day))
    np.testing.assert_array_equal(short.weights, result.weights[: day + 1])
    np.testing.assert_array_equal(short.returns, result.returns[: day + 1])


def test_todays_book_ignores_todays_prices(market, result):
    """Change one day's prices. The positions chosen that day can drift but the plan cannot use them."""
    day = 2000
    books = build(market, covariances(market.returns))
    cut = market.until(day)
    again = build(cut, covariances(cut.returns))
    for name in books:
        np.testing.assert_allclose(again[name][day - 1], books[name][day - 1])


# --- Risk ---------------------------------------------------------------------


def test_the_book_is_inside_its_limits_every_single_day(market, result):
    limits, covariance = Limits(), covariances(market.returns)
    for t in range(result.start, len(market.dates)):
        w, c = result.weights[t], covariance[t - 1]
        assert np.abs(w).max() <= limits.name + 1e-9
        assert np.abs(w).sum() <= limits.gross + 1e-9
        assert abs(w.sum()) <= limits.net + 1e-9
        assert abs(w @ betas(c)) <= limits.beta + 1e-9
        assert volatility(w, c) <= limits.volatility + 1e-9


def test_limits_hold_for_wild_books(market):
    rng, c = np.random.default_rng(0), covariances(market.returns)[-1]
    for _ in range(300):
        w, _ = fit(rng.normal(size=20) * rng.uniform(0.01, 5), c, Limits())
        assert np.abs(w).max() <= 0.35 + 1e-9
        assert abs(w.sum()) <= 0.10 + 1e-9
        assert volatility(w, c) <= 0.12 + 1e-9


def test_a_book_inside_its_limits_is_left_alone(market):
    w = np.zeros(20)
    w[0], w[1] = 0.01, -0.01
    fitted, hit = fit(w, covariances(market.returns)[-1], Limits())
    np.testing.assert_array_equal(fitted, w)
    assert hit == []


def test_value_at_risk_on_a_known_distribution():
    history = np.arange(-100, 100)[:, None] / 1000
    assert value_at_risk(np.array([1.0]), history, rescale=False) == pytest.approx(0.098, abs=0.001)


def test_rescaled_risk_estimate_passes_where_the_plain_one_fails(market, result):
    plain = var_backtest(result.weights, market.returns, result.start, rescale=False)
    better = var_backtest(result.weights, market.returns, result.start, rescale=True)
    assert plain["p_value"] < 0.01
    assert better["p_value"] > 0.05


# --- Pods ---------------------------------------------------------------------


def test_pods_hold_as_much_long_as_short(market):
    for name, book in build(market, covariances(market.returns)).items():
        np.testing.assert_allclose(book.sum(axis=1), 0, atol=1e-9, err_msg=name)


def test_ranks_ignore_the_size_of_an_outlier():
    np.testing.assert_array_equal(neutral_ranks(np.array([[1.0, 2.0, 3.0]])), neutral_ranks(np.array([[1.0, 2.0, 9e9]])))


def test_a_losing_pod_is_cut_then_shut_then_given_a_fresh_start():
    pod, stops = Pod("Test"), Stops()
    assert pod.capital(0, stops) == 1.0
    pod.level = 0.94
    assert pod.capital(1, stops) == 0.5
    pod.level = 0.89
    assert pod.capital(2, stops) == 0.0
    assert pod.capital(2 + stops.bench - 1, stops) == 0.0
    assert pod.capital(2 + stops.bench, stops) == 1.0
    assert pod.fired == 1


def test_pod_and_hedge_returns_add_up_to_the_fund(result):
    parts = sum(result.pod_returns.values()) + result.hedge
    np.testing.assert_allclose(parts, result.returns, atol=1e-12)


def test_higher_costs_never_help(market, result):
    pricey = run(market, costs=Costs(trade=0.002))
    assert stats(pricey.returns)["yearly"] < stats(result.returns)["yearly"]


# --- Investor books -----------------------------------------------------------


def test_split_never_loses_a_cent():
    rng = np.random.default_rng(1)
    for _ in range(500):
        weights = rng.integers(0, 10**9, size=rng.integers(1, 8)).tolist()
        amount = int(rng.integers(-(10**7), 10**7))
        assert sum(split(amount, weights)) == (amount if sum(weights) else 0)


def test_nobody_pays_twice_for_the_same_gain():
    books = Books(management_rate=0)
    books.subscribe("Ann", 100_00)
    books.earn(0.10)
    books.charge_performance()
    ann = books.investors["Ann"]
    assert (ann.performance, ann.balance) == (2_00, 108_00)
    books.earn(-0.10)
    books.charge_performance()
    books.earn(0.10)  # back up, but still under the old high
    books.charge_performance()
    assert ann.performance == 2_00


def test_a_late_investor_pays_on_their_own_recovery():
    books = Books(management_rate=0)
    books.subscribe("Early", 100_00)
    books.earn(-0.50)
    books.subscribe("Late", 100_00)
    books.earn(0.20)
    books.charge_performance()
    assert books.investors["Early"].performance == 0
    assert books.investors["Late"].performance == 4_00


def test_books_balance_through_a_messy_life():
    rng, books = np.random.default_rng(2), Books()
    for step in range(3000):
        name = f"Investor {rng.integers(6)}"
        action = rng.random()
        if action < 0.05:
            books.subscribe(name, int(rng.integers(1, 10**9)))
        elif action < 0.09 and name in books.investors and books.investors[name].balance:
            books.redeem(name, int(rng.integers(1, books.investors[name].balance + 1)))
        books.earn(float(rng.normal(0, 0.02)))
        if step % 21 == 0:
            books.charge_management()
        if step % 252 == 0:
            books.charge_performance()
        assert books.difference() == 0
    assert all(p.balance >= 0 for p in books.investors.values())


def test_withdrawing_more_than_you_have_is_refused():
    books = Books()
    books.subscribe("Ann", 100)
    with pytest.raises(ValueError):
        books.redeem("Ann", 101)


def test_fees_can_only_lower_the_value(market, result):
    s = result.start
    net, books = net_of_fees(market.dates[s:], result.returns[s:])
    assert (net <= np.cumprod(1 + result.returns[s:]) + 1e-6).all()
    assert books.difference() == 0


def test_report_is_written(market, result, tmp_path):
    write(summarize(market, result, Limits()), tmp_path / "report.html")
    page = (tmp_path / "report.html").read_text()
    assert "/*DATA*/null" not in page
    assert "NaN" not in page
