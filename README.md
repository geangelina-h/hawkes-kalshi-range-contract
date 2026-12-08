# Pricing a Kalshi Bitcoin Range Contract with Hawkes Jumps

Final project for BUSN 35141 (Advanced Options), December 2026.
Angelina Huang and Tatevik Nalbandyan.

**Question.** Find a range option contract in a prediction market and study its price as a function of volatility and the Hawkes process parameters.

**Contract.** Kalshi's year-end 2026 Bitcoin contract (`KXBTCY-27JAN0100`) lists 28 price ranges for Bitcoin on January 1, 2027. Each range pays $1 if Bitcoin ends inside it, so a price of 7¢ means about a 7% (risk-neutral) chance. We price it on March 21, 2026 (286 days to expiry, Bitcoin at $70,654). Our main range is $70,000–75,000, the one that contains that day's price.

## Model

Black–Scholes plus jumps, with jump times from a Hawkes process:

```
dS/S = (r − κλ) dt + σ dW + (e^Q − 1) dN          κ = E[e^Q] − 1
dλ   = β (λ∞ − λ) dt + α dN                        α/β < 1
```

- **Black–Scholes part:** σ, the volatility of ordinary daily moves.
- **Jump size Q:** the log size of one jump, mean 0 and sd 7%. The code uses a uniform jump size by default, as in the class slides. A normal jump size with the same mean and sd changes prices by less than 0.01¢.
- **Jump timing (Hawkes):** base rate λ∞, kick α, fade speed β. With α = 0 the model is Merton's jump diffusion with Poisson jumps.

Given the jump path, ln S_T is normal, so each range has a Black–Scholes price, and the model price is the average over jump paths. We compute it two ways, which agree to about 0.01¢:

- `ladder_exact`: characteristic function and Fourier (COS) inversion.
- `ladder_mc`: Ogata-thinning simulation.

## Parameters (all from Bitcoin data)

| Parameter | Value | Source |
|---|---|---|
| Volatility σ | 35.9% | last year, non-jump days |
| Jump size sd | 7% | jump days of the last 3 years |
| Average jump | 0% | all years (history gives +0.3%) |
| Base rate λ∞ | 10.1 a year | = 12.6 × (1 − 0.2) |
| Kick α | 20 | maximum likelihood |
| Fade speed β | 100 a year | maximum likelihood (99.8) |
| Clustering α/β | 0.2 | maximum likelihood (0.22) |

A jump day is a day whose move is more than 3 times the standard deviation of the previous 30 days. This gives 136 jump days in 10.8 years (about 12.6 a year). A normal distribution would give only about 11.

## Main results

- **Volatility moves probability from the main range to the tails.** As σ rises from 10% to 100%, the main range falls from 11.9¢ to 2.7¢. Unlike a call, a range contract can lose value when volatility rises.
- **Every Hawkes parameter that adds jumps does the same.** A higher λ∞ or α, or a lower β, makes the main range cheaper and both tails dearer.
- **α works mainly by adding jumps, not by grouping them.** Bitcoin's clustering is weak (α/β = 0.2), so a Poisson model with the same expected number of jumps gives almost the same prices.
- **Reality check against Kalshi.** Over 209 days the model matches Kalshi on the main range (9.5¢ vs 9.0¢ on average), but Kalshi charges more for both tails. Hawkes is only slightly closer to Kalshi than Poisson and Black–Scholes. The gain is clear only right after a jump.

## Files

| File | What it is |
|---|---|
| `Final_Project.ipynb` | All code, results and explanations, already executed (about 1 minute to re-run). Section 5 is the main result; Section 7 is the reality check against Kalshi. |
| `hawkes_model.py` | Pricing, estimation and data-loading functions used by the notebook. |
| `figures/` | Charts used in the report and the notebook. |
| `data/kalshi_yearend_monthly.csv` | Main contract, once a month from March to November 2026. |
| `data/kalshi_yearend_daily.csv` | The same contract on every day with quotes for all 28 ranges (263 days), with the Bitcoin price and the T-bill rate. |
| `data/kalshi_weekly.csv` | Extra check: 46 settled weekly contracts. |
| `data/kalshi_KXBTCY_snapshot_*.csv`, `data/snapshots.json` | The year-end contract on 8 dates, used for code checks. |
| `data/btc_usd_daily_coinbase.csv`, `data/btc_usd_hourly_coinbase.csv` | Bitcoin prices since 2016. |

## Data sources

- Bitcoin prices: Coinbase Exchange public API (BTC-USD), used as a stand-in for Kalshi's settlement index (CF Benchmarks BRTI).
- Contract prices: Kalshi public API.
- Risk-free rate: 3-month T-bill rate (FRED series DTB3), converted to continuous compounding. Kalshi pays 3.5% interest on open positions, so prices are discounted at the T-bill rate minus 3.5%.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Final_Project.ipynb
```

To change the jump mean, jump sd, β or α/β, edit the "OUR CHOICES" cell at the top of the notebook and run all cells.

## Limitations

- Parameters are estimated from history (real-world), not implied from option prices (risk-neutral).
- The jump-size distribution is assumed.
- Coinbase prices stand in for the settlement index.
- Fees and bid-ask spreads are ignored.
