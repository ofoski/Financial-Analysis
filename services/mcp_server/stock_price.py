"""Real stock prices via yfinance, for any currently listed ticker.

yfinance rewrites past prices so that later stock splits don't look like crashes: after
NVIDIA's 10-for-1 split in June 2024, its January 2023 price shows as $20.36 instead of the
$203.65 it traded at. That's right for measuring price changes over time, but a report from
January 2023 counts shares and earnings per share from before the split. So for one date this
module also gives the price on a report's share basis: yfinance's price times every split after
the report was filed (or after the date itself), taken from yfinance's own split list (the same
list Yahoo uses to rewrite the prices). A report filed after a split (a late filer) already gives
its per-share numbers after that split, so only splits after the filing date are undone.
"""
from datetime import date as date_cls
from datetime import timedelta

import yfinance as yf

INTERVALS = {"day": "1d", "1d": "1d", "week": "1wk", "1wk": "1wk", "month": "1mo", "1mo": "1mo"}


def yahoo_ticker(ticker):
    """The ticker as Yahoo writes it: a class ticker with a dot (BRK.B) uses a dash (BRK-B)."""
    return ticker.strip().upper().replace(".", "-")


def live_price(ticker):
    """The current price and its currency, or None if Yahoo has no price for the ticker."""
    try:
        info = yf.Ticker(ticker).fast_info
        return {"ticker": ticker, "date": "live", "price": round(float(info["lastPrice"]), 4),
                "currency": info["currency"]}
    except (KeyError, TypeError, ValueError):
        return None


def price_on(ticker, on_date, report_filed=None):
    """The closing price on on_date, or on the last trading day before it (weekends, holidays):
    the price on the share basis of a report filed on report_filed (default: on_date itself, so
    the price as traded that day), for use with that report's share count or earnings per share;
    the adjusted close, for comparing prices over time; and the splits undone between the two.
    None if Yahoo has no price in the week up to that date."""
    target = date_cls.fromisoformat(on_date)
    window = {"start": (target - timedelta(days=7)).isoformat(), "end": (target + timedelta(days=1)).isoformat()}
    stock = yf.Ticker(ticker)
    raw = stock.history(**window, auto_adjust=False)
    adjusted = stock.history(**window, auto_adjust=True)
    if raw.empty or adjusted.empty:
        return None
    trading_day = raw.index[-1]
    basis_day = date_cls.fromisoformat(report_filed) if report_filed else trading_day.date()
    undone = [(day.strftime("%Y-%m-%d"), float(ratio)) for day, ratio in stock.splits.items() if day.date() > basis_day]
    factor = 1.0
    for _, ratio in undone:
        factor *= ratio
    return {"ticker": ticker, "date": trading_day.strftime("%Y-%m-%d"),
            "price_on_report_basis": round(float(raw["Close"].iloc[-1]) * factor, 4),
            "adjusted_close": round(float(adjusted["Close"].iloc[-1]), 4),
            "splits_undone": undone}


def price_history(ticker, start, end, interval):
    """Adjusted closing prices (splits and dividends) from start to end, at the interval
    (day, week or month), as two lists: {"dates": [...], "adjusted_close": [...]}.
    None if Yahoo has no prices in that range."""
    history = yf.Ticker(ticker).history(
        start=start, end=(date_cls.fromisoformat(end) + timedelta(days=1)).isoformat(),
        interval=INTERVALS[interval], auto_adjust=True)
    if history.empty:
        return None
    return {"ticker": ticker, "interval": interval,
            "dates": [day.strftime("%Y-%m-%d") for day in history.index],
            "adjusted_close": [round(float(price), 4) for price in history["Close"]]}


def get_prices(ticker, start=None, end=None, interval="day", report_filed=None):
    """The live price (no dates), one date's prices (start only, on the share basis of a report
    filed on report_filed), or the adjusted price history between start and end at the interval.
    None when Yahoo has no data."""
    ticker = yahoo_ticker(ticker)
    if start is None:
        return live_price(ticker)
    if end is None:
        return price_on(ticker, start, report_filed)
    return price_history(ticker, start, end, interval)
