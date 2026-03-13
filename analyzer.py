#!/usr/bin/env python3
"""
Polymarket BTC 15-Minute Market Wallet Analyzer

Fetches trade data from Polymarket's public APIs, analyzes wallet performance,
detects straddle strategies, and outputs rich terminal tables + JSON/text reports.
"""

import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

import pandas as pd
import requests
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GAMMA_API = "https://gamma-api.polymarket.com"
DATA_API = "https://data-api.polymarket.com"
CLOB_API = "https://clob.polymarket.com"

REQUEST_TIMEOUT = 30
RATE_LIMIT_DELAY = 0.25  # seconds between API calls
MAX_RETRIES = 3
MIN_TRADES_FILTER = 20
TOP_N_WALLETS = 20

console = Console()

# ---------------------------------------------------------------------------
# HTTP helpers with retry + rate limiting
# ---------------------------------------------------------------------------

_last_request_time = 0.0


def _rate_limit():
    """Enforce minimum delay between API calls."""
    global _last_request_time
    elapsed = time.time() - _last_request_time
    if elapsed < RATE_LIMIT_DELAY:
        time.sleep(RATE_LIMIT_DELAY - elapsed)
    _last_request_time = time.time()


def api_get(url: str, params: dict | None = None) -> dict | list | None:
    """GET with retries, rate limiting, and error handling."""
    for attempt in range(1, MAX_RETRIES + 1):
        _rate_limit()
        try:
            resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 429:
                wait = min(2**attempt, 30)
                console.print(
                    f"[yellow]Rate limited, waiting {wait}s (attempt {attempt}/{MAX_RETRIES})[/yellow]"
                )
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as exc:
            if attempt == MAX_RETRIES:
                console.print(f"[red]API error after {MAX_RETRIES} retries: {exc}[/red]")
                return None
            time.sleep(1)
    return None


# ---------------------------------------------------------------------------
# Step 1: Discover BTC 15-minute markets via Gamma API
# ---------------------------------------------------------------------------


def fetch_btc_15m_markets() -> list[dict]:
    """Fetch closed BTC 15-minute Up/Down markets from Gamma."""
    console.print("\n[bold cyan]Step 1:[/bold cyan] Discovering BTC 15-minute markets...")

    all_markets = []
    offset = 0
    page_size = 100

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Fetching market pages...", total=None)

        while True:
            data = api_get(
                f"{GAMMA_API}/events",
                params={
                    "closed": "true",
                    "limit": page_size,
                    "offset": offset,
                    "order": "closedTime",
                    "ascending": "false",
                },
            )
            if not data or not isinstance(data, list) or len(data) == 0:
                break

            for event in data:
                slug = event.get("slug", "")
                if "btc-updown-15m" not in slug:
                    continue

                # Each event has nested markets
                markets = event.get("markets", [])
                for mkt in markets:
                    all_markets.append(
                        {
                            "id": mkt.get("id"),
                            "condition_id": mkt.get("conditionId"),
                            "question": mkt.get("question", ""),
                            "slug": mkt.get("slug", slug),
                            "end_date": mkt.get("endDate"),
                            "outcomes": mkt.get("outcomes"),
                            "outcome_prices": mkt.get("outcomePrices"),
                            "clob_token_ids": mkt.get("clobTokenIds"),
                            "volume": float(mkt.get("volumeNum", 0) or mkt.get("volume", 0) or 0),
                            "closed_time": mkt.get("closedTime") or event.get("closedTime"),
                            "event_start_time": mkt.get("eventStartTime") or event.get("startDate"),
                        }
                    )

            progress.update(task, advance=len(data), description=f"Fetching... ({len(all_markets)} BTC 15m markets found)")
            offset += page_size

            # Stop after gathering enough or no more pages
            if len(data) < page_size:
                break
            # Cap at a reasonable number of pages to avoid endless pagination
            if offset >= 2000:
                break

        progress.update(task, description=f"Done: {len(all_markets)} markets")

    console.print(f"  Found [green]{len(all_markets)}[/green] closed BTC 15-minute markets")
    return all_markets


# ---------------------------------------------------------------------------
# Step 2: Fetch trades for each market from Data API
# ---------------------------------------------------------------------------


def fetch_trades_for_markets(markets: list[dict]) -> list[dict]:
    """Fetch all trades for the given markets from the Data API."""
    console.print("\n[bold cyan]Step 2:[/bold cyan] Fetching trades for all markets...")

    all_trades = []
    # Build lookup: condition_id -> market metadata
    market_lookup = {}
    for m in markets:
        cid = m.get("condition_id")
        if cid:
            market_lookup[cid] = m

    condition_ids = list(market_lookup.keys())
    if not condition_ids:
        console.print("[red]No condition IDs found.[/red]")
        return []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Fetching trades...", total=len(condition_ids))

        # Fetch trades per market (Data API supports comma-separated condition IDs,
        # but we batch in small groups to keep responses manageable)
        batch_size = 5
        for i in range(0, len(condition_ids), batch_size):
            batch = condition_ids[i : i + batch_size]
            market_param = ",".join(batch)

            offset = 0
            while True:
                data = api_get(
                    f"{DATA_API}/trades",
                    params={
                        "market": market_param,
                        "limit": 10000,
                        "offset": offset,
                        "takerOnly": "false",
                    },
                )
                if not data or not isinstance(data, list) or len(data) == 0:
                    break

                for trade in data:
                    cid = trade.get("conditionId", "")
                    mkt = market_lookup.get(cid, {})
                    trade["_market_end_date"] = mkt.get("end_date")
                    trade["_market_outcome_prices"] = mkt.get("outcome_prices")
                    trade["_market_outcomes"] = mkt.get("outcomes")
                    trade["_market_event_start"] = mkt.get("event_start_time")

                all_trades.extend(data)
                if len(data) < 10000:
                    break
                offset += len(data)
                if offset >= 10000:
                    break  # Data API max offset

            progress.update(task, advance=len(batch), description=f"Fetching trades... ({len(all_trades)} total)")

    console.print(f"  Fetched [green]{len(all_trades)}[/green] trades across {len(condition_ids)} markets")
    return all_trades


# ---------------------------------------------------------------------------
# Step 3: Analyze wallets
# ---------------------------------------------------------------------------


def _parse_outcome_prices(raw: str | None) -> dict[int, float]:
    """Parse outcome prices JSON string -> {index: price}."""
    if not raw:
        return {}
    try:
        prices = json.loads(raw)
        return {i: float(p) for i, p in enumerate(prices)}
    except (json.JSONDecodeError, ValueError):
        return {}


def _parse_outcomes(raw: str | None) -> dict[int, str]:
    """Parse outcomes JSON string -> {index: name}."""
    if not raw:
        return {}
    try:
        names = json.loads(raw)
        return {i: n for i, n in enumerate(names)}
    except (json.JSONDecodeError, ValueError):
        return {}


def _is_winning_outcome(outcome_index: int, outcome_prices: dict[int, float]) -> bool:
    """Check if the outcome_index corresponds to the winning outcome (price == 1)."""
    return outcome_prices.get(outcome_index, 0) >= 0.99


def analyze_wallets(trades: list[dict]) -> pd.DataFrame:
    """Aggregate per-wallet statistics from trade data."""
    console.print("\n[bold cyan]Step 3:[/bold cyan] Analyzing wallet performance...")

    wallet_stats: dict[str, dict] = defaultdict(
        lambda: {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "total_pnl": 0.0,
            "total_size_usdc": 0.0,
            "timestamps": [],
            "markets_traded": set(),
            "entry_times_before_resolution": [],
        }
    )

    skipped = 0
    for trade in trades:
        wallet = trade.get("proxyWallet")
        if not wallet:
            skipped += 1
            continue

        side = trade.get("side", "").upper()
        price = float(trade.get("price", 0))
        size = float(trade.get("size", 0))
        outcome_index = trade.get("outcomeIndex")
        ts = trade.get("timestamp")
        cid = trade.get("conditionId", "")

        outcome_prices = _parse_outcome_prices(trade.get("_market_outcome_prices"))

        if outcome_index is None or not outcome_prices:
            skipped += 1
            continue

        cost = price * size  # USDC spent/received

        # Determine P&L:
        # BUY side: bought shares at `price`. If outcome won, shares worth 1.0; else 0.
        # SELL side: sold shares at `price`. If outcome won, gave up shares worth 1.0; else 0.
        won = _is_winning_outcome(outcome_index, outcome_prices)

        if side == "BUY":
            pnl = (1.0 - price) * size if won else -price * size
        elif side == "SELL":
            pnl = price * size if not won else -(1.0 - price) * size
        else:
            skipped += 1
            continue

        ws = wallet_stats[wallet]
        ws["total_trades"] += 1
        ws["total_pnl"] += pnl
        ws["total_size_usdc"] += cost

        if side == "BUY":
            if won:
                ws["wins"] += 1
            else:
                ws["losses"] += 1
        else:
            # For sells: profiting when outcome loses
            if not won:
                ws["wins"] += 1
            else:
                ws["losses"] += 1

        if ts:
            ws["timestamps"].append(int(ts))
        ws["markets_traded"].add(cid)

        # Time before resolution
        end_date_str = trade.get("_market_end_date")
        if end_date_str and ts:
            try:
                end_dt = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
                trade_dt = datetime.fromtimestamp(int(ts), tz=timezone.utc)
                delta = (end_dt - trade_dt).total_seconds()
                if 0 < delta < 86400:  # sanity: within 1 day
                    ws["entry_times_before_resolution"].append(delta)
            except (ValueError, OSError):
                pass

    if skipped:
        console.print(f"  [dim]Skipped {skipped} trades with missing data[/dim]")

    # Build DataFrame
    rows = []
    for wallet, stats in wallet_stats.items():
        n = stats["total_trades"]
        if n == 0:
            continue
        timestamps = sorted(stats["timestamps"])
        if len(timestamps) >= 2:
            span_days = max((timestamps[-1] - timestamps[0]) / 86400, 1)
            trades_per_day = n / span_days
        else:
            trades_per_day = n

        entry_times = stats["entry_times_before_resolution"]
        avg_entry_before_resolution = (
            sum(entry_times) / len(entry_times) if entry_times else 0
        )

        rows.append(
            {
                "wallet": wallet,
                "total_trades": n,
                "wins": stats["wins"],
                "losses": stats["losses"],
                "win_rate": (stats["wins"] / n * 100) if n > 0 else 0,
                "total_pnl": round(stats["total_pnl"], 2),
                "avg_position_usdc": round(stats["total_size_usdc"] / n, 2),
                "trades_per_day": round(trades_per_day, 2),
                "avg_entry_before_resolution_sec": round(avg_entry_before_resolution, 1),
                "markets_count": len(stats["markets_traded"]),
            }
        )

    df = pd.DataFrame(rows)
    console.print(f"  Analyzed [green]{len(df)}[/green] unique wallets")
    return df


# ---------------------------------------------------------------------------
# Step 4: Detect straddle strategies
# ---------------------------------------------------------------------------


def detect_straddles(trades: list[dict], top_wallets: list[str]) -> list[dict]:
    """
    Detect straddle patterns: same wallet buying both outcomes on the same market.
    Look for entry prices in the 0.25-0.35 range.
    """
    console.print("\n[bold cyan]Step 4:[/bold cyan] Detecting straddle strategies...")

    top_set = set(top_wallets)

    # Group trades: (wallet, conditionId) -> list of trades
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for t in trades:
        w = t.get("proxyWallet")
        cid = t.get("conditionId")
        if w in top_set and cid:
            grouped[(w, cid)].append(t)

    straddles = []
    for (wallet, cid), market_trades in grouped.items():
        # Separate by outcome
        by_outcome: dict[int, list[dict]] = defaultdict(list)
        for t in market_trades:
            if t.get("side", "").upper() == "BUY":
                oi = t.get("outcomeIndex")
                if oi is not None:
                    by_outcome[oi].append(t)

        # Straddle requires buys on at least 2 different outcomes
        if len(by_outcome) < 2:
            continue

        outcome_prices_raw = market_trades[0].get("_market_outcome_prices")
        outcome_prices = _parse_outcome_prices(outcome_prices_raw)
        outcomes_raw = market_trades[0].get("_market_outcomes")
        outcomes = _parse_outcomes(outcomes_raw)

        legs = []
        total_cost = 0.0
        total_payout = 0.0

        for oi, oi_trades in by_outcome.items():
            prices = [float(t.get("price", 0)) for t in oi_trades]
            sizes = [float(t.get("size", 0)) for t in oi_trades]
            avg_price = sum(p * s for p, s in zip(prices, sizes)) / max(sum(sizes), 1e-9)
            total_size = sum(sizes)
            cost = sum(p * s for p, s in zip(prices, sizes))

            won = _is_winning_outcome(oi, outcome_prices)
            payout = total_size if won else 0.0

            total_cost += cost
            total_payout += payout

            legs.append(
                {
                    "outcome_index": oi,
                    "outcome_name": outcomes.get(oi, f"Outcome {oi}"),
                    "avg_entry_price": round(avg_price, 4),
                    "total_size": round(total_size, 2),
                    "cost": round(cost, 2),
                    "won": won,
                    "payout": round(payout, 2),
                }
            )

        # Check if entry prices are in the straddle range (0.25 - 0.35)
        entry_prices = [leg["avg_entry_price"] for leg in legs]
        is_straddle_range = any(0.20 <= p <= 0.40 for p in entry_prices)

        profit = total_payout - total_cost
        profit_factor = total_payout / total_cost if total_cost > 0 else 0

        straddles.append(
            {
                "wallet": wallet,
                "condition_id": cid,
                "question": market_trades[0].get("title", ""),
                "legs": legs,
                "total_cost": round(total_cost, 2),
                "total_payout": round(total_payout, 2),
                "profit": round(profit, 2),
                "profit_factor": round(profit_factor, 4),
                "is_straddle_price_range": is_straddle_range,
            }
        )

    console.print(f"  Found [green]{len(straddles)}[/green] potential straddle positions")
    in_range = sum(1 for s in straddles if s["is_straddle_price_range"])
    console.print(f"  Of those, [green]{in_range}[/green] have entries in the 0.20-0.40 price range")
    return straddles


# ---------------------------------------------------------------------------
# Step 5: Display and output
# ---------------------------------------------------------------------------


def display_top_wallets(df: pd.DataFrame) -> pd.DataFrame:
    """Display top wallets sorted by win rate (min trades filter applied)."""
    console.print("\n[bold cyan]Step 5:[/bold cyan] Top wallets by win rate")

    filtered = df[df["total_trades"] >= MIN_TRADES_FILTER].copy()
    if filtered.empty:
        console.print(f"[yellow]No wallets with >= {MIN_TRADES_FILTER} trades found.[/yellow]")
        # Fallback: show top by trade count regardless
        filtered = df.nlargest(TOP_N_WALLETS, "total_trades").copy()
        if filtered.empty:
            console.print("[red]No wallet data available.[/red]")
            return pd.DataFrame()

    top = filtered.nlargest(TOP_N_WALLETS, "win_rate")

    table = Table(
        title=f"Top {len(top)} Wallets by Win Rate (min {MIN_TRADES_FILTER} trades)",
        show_lines=True,
        expand=True,
    )
    table.add_column("#", style="dim", width=3)
    table.add_column("Wallet", style="cyan", max_width=14)
    table.add_column("Trades", justify="right")
    table.add_column("Win Rate", justify="right")
    table.add_column("W/L", justify="right")
    table.add_column("P&L (USDC)", justify="right")
    table.add_column("Avg Pos ($)", justify="right")
    table.add_column("Trades/Day", justify="right")
    table.add_column("Avg Entry (s)", justify="right", max_width=10)
    table.add_column("Markets", justify="right")

    for i, (_, row) in enumerate(top.iterrows(), 1):
        pnl = row["total_pnl"]
        pnl_style = "green" if pnl >= 0 else "red"
        wr = row["win_rate"]
        wr_style = "green" if wr >= 55 else ("yellow" if wr >= 45 else "red")

        table.add_row(
            str(i),
            row["wallet"][:6] + "..." + row["wallet"][-4:],
            str(row["total_trades"]),
            f"[{wr_style}]{wr:.1f}%[/{wr_style}]",
            f"{row['wins']}/{row['losses']}",
            f"[{pnl_style}]{pnl:+,.2f}[/{pnl_style}]",
            f"{row['avg_position_usdc']:,.2f}",
            f"{row['trades_per_day']:.1f}",
            f"{row['avg_entry_before_resolution_sec']:.0f}",
            str(row["markets_count"]),
        )

    console.print(table)
    return top


def display_straddles(straddles: list[dict]):
    """Display straddle detection results."""
    if not straddles:
        console.print("\n[yellow]No straddle positions detected.[/yellow]")
        return

    # Focus on actual straddle-range entries
    in_range = [s for s in straddles if s["is_straddle_price_range"]]
    display_list = in_range if in_range else straddles[:20]

    table = Table(
        title=f"Straddle Patterns Detected ({len(in_range)} in 0.20-0.40 range / {len(straddles)} total)",
        show_lines=True,
        expand=True,
    )
    table.add_column("Wallet", style="cyan", max_width=14)
    table.add_column("Market", max_width=40)
    table.add_column("Legs", max_width=50)
    table.add_column("Cost", justify="right")
    table.add_column("Payout", justify="right")
    table.add_column("Profit", justify="right")
    table.add_column("PF", justify="right")

    for s in display_list[:30]:
        legs_str = " | ".join(
            f"{l['outcome_name']}: {l['avg_entry_price']:.2f} x{l['total_size']:.0f}"
            + (" W" if l["won"] else " L")
            for l in s["legs"]
        )
        profit = s["profit"]
        p_style = "green" if profit >= 0 else "red"

        table.add_row(
            s["wallet"][:6] + "..." + s["wallet"][-4:],
            s["question"][:40],
            legs_str,
            f"${s['total_cost']:,.2f}",
            f"${s['total_payout']:,.2f}",
            f"[{p_style}]${profit:+,.2f}[/{p_style}]",
            f"{s['profit_factor']:.2f}",
        )

    console.print(table)


def save_results(df: pd.DataFrame, top_df: pd.DataFrame, straddles: list[dict]):
    """Save full results to JSON and top wallet report to text."""
    console.print("\n[bold cyan]Saving outputs...[/bold cyan]")

    # results.json - full dataset
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_wallets_analyzed": len(df),
        "min_trades_filter": MIN_TRADES_FILTER,
        "wallets": df.to_dict(orient="records") if not df.empty else [],
        "straddles": straddles,
    }
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    console.print(f"  Saved [green]results.json[/green] ({len(df)} wallets)")

    # top_wallet_report.txt
    lines = [
        "=" * 70,
        "POLYMARKET BTC 15-MINUTE MARKET - TOP WALLET ANALYSIS",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "=" * 70,
        "",
    ]

    if not top_df.empty:
        lines.append(f"Top {len(top_df)} Wallets by Win Rate (min {MIN_TRADES_FILTER} trades)")
        lines.append("-" * 70)

        for i, (_, row) in enumerate(top_df.iterrows(), 1):
            lines.append(f"\n#{i}: {row['wallet']}")
            lines.append(f"    Trades:    {row['total_trades']}")
            lines.append(f"    Win Rate:  {row['win_rate']:.1f}%  ({row['wins']}W / {row['losses']}L)")
            lines.append(f"    P&L:       ${row['total_pnl']:+,.2f} USDC")
            lines.append(f"    Avg Pos:   ${row['avg_position_usdc']:,.2f}")
            lines.append(f"    Trades/Day: {row['trades_per_day']:.1f}")
            lines.append(f"    Avg Entry:  {row['avg_entry_before_resolution_sec']:.0f}s before resolution")
            lines.append(f"    Markets:   {row['markets_count']}")

    # Straddle section
    lines.append("\n" + "=" * 70)
    lines.append("STRADDLE STRATEGY DETECTION")
    lines.append("=" * 70)

    if straddles:
        in_range = [s for s in straddles if s["is_straddle_price_range"]]
        lines.append(f"\nTotal straddle positions: {len(straddles)}")
        lines.append(f"In target range (0.20-0.40): {len(in_range)}")

        # Summarize by wallet
        wallet_straddle_count: dict[str, int] = defaultdict(int)
        wallet_straddle_profit: dict[str, float] = defaultdict(float)
        for s in straddles:
            wallet_straddle_count[s["wallet"]] += 1
            wallet_straddle_profit[s["wallet"]] += s["profit"]

        lines.append("\nStraddle Summary by Wallet:")
        lines.append("-" * 70)
        for w in sorted(wallet_straddle_count, key=lambda x: wallet_straddle_count[x], reverse=True)[:20]:
            lines.append(
                f"  {w[:10]}...{w[-4:]}  "
                f"Straddles: {wallet_straddle_count[w]:>4}  "
                f"Net P&L: ${wallet_straddle_profit[w]:>+10,.2f}"
            )
    else:
        lines.append("\nNo straddle positions detected.")

    with open("top_wallet_report.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    console.print(f"  Saved [green]top_wallet_report.txt[/green]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    console.print("[bold magenta]" + "=" * 60 + "[/bold magenta]")
    console.print("[bold magenta] Polymarket BTC 15-Minute Market Wallet Analyzer[/bold magenta]")
    console.print("[bold magenta]" + "=" * 60 + "[/bold magenta]")

    # Step 1: Discover markets
    markets = fetch_btc_15m_markets()
    if not markets:
        console.print("[red]No BTC 15-minute markets found. Exiting.[/red]")
        sys.exit(1)

    # Step 2: Fetch trades
    trades = fetch_trades_for_markets(markets)
    if not trades:
        console.print("[red]No trades found. Exiting.[/red]")
        sys.exit(1)

    # Step 3: Analyze wallets
    df = analyze_wallets(trades)
    if df.empty:
        console.print("[red]No wallet data to analyze. Exiting.[/red]")
        sys.exit(1)

    # Step 4: Display top wallets
    top_df = display_top_wallets(df)

    # Step 5: Detect straddles for top wallets
    top_wallets = top_df["wallet"].tolist() if not top_df.empty else []
    # Also include wallets with most trades for broader straddle detection
    most_active = df.nlargest(50, "total_trades")["wallet"].tolist()
    straddle_wallets = list(set(top_wallets + most_active))
    straddles = detect_straddles(trades, straddle_wallets)

    # Display straddles
    display_straddles(straddles)

    # Save outputs
    save_results(df, top_df, straddles)

    # Summary
    console.print("\n[bold green]Analysis complete![/bold green]")
    console.print(f"  Markets analyzed:  {len(markets)}")
    console.print(f"  Total trades:      {len(trades)}")
    console.print(f"  Unique wallets:    {len(df)}")
    console.print(f"  Straddle patterns: {len(straddles)}")


if __name__ == "__main__":
    main()
