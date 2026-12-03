# Israeli 2026 General Election Forecasting Model

A probabilistic election forecasting pipeline built in Python. The model aggregates official pre-election polls, applies statistical time-decay and sample-size weighting, simulates the 120-seat Knesset allocation using Israel's two-tier Bader-Ofer method (including official surplus-vote agreements), and quantifies electoral uncertainty via a 1,000-run Monte Carlo simulation.

This forecasting model placed 3rd in the 2026 election forecasting competition. See the [official competition results](https://barakino.github.io/election-2026-results/#misses) for full leaderboard details.
---

## Executive Summary & Final Forecast

Based on **36 official pre-election polls** published during the final ~3.5 weeks (25 days) of the campaign, the model projects the following seat distribution across the 120-seat parliament:

| Party | Pass Prob. | Mean Seats | Projected Seats | 95% Confidence Interval |
| :--- | :---: | :---: | :---: | :---: |
| **Likud** | 100.0% | 23.7 | **24** | 23 - 25 |
| **Yashar!** | 100.0% | 22.0 | **22** | 21 - 23 |
| **Yachad** | 100.0% | 13.2 | **13** | 12 - 14 |
| **Democrats** | 100.0% | 9.1 | **9** | 8 - 10 |
| **Joint List** | 100.0% | 8.6 | **9** | 8 - 9 |
| **Otzma Yehudit** | 100.0% | 8.1 | **8** | 7 - 9 |
| **Shas** | 100.0% | 7.9 | **8** | 7 - 9 |
| **United Torah Judaism (JUT)** | 100.0% | 7.5 | **8** | 7 - 8 |
| **Yisrael Beytenu** | 100.0% | 7.2 | **7** | 7 - 8 |
| **Religious Zionism** | 100.0% | 6.8 | **7** | 6 - 7 |
| **Ra'am** | 100.0% | 5.5 | **6** | 5 - 6 |
| **Reservists (HaMiluimnikim)** | 6.4% | 0.3 | **0** | 0 - 4 |
| **Amcha Yisrael** | 0.2% | 0.0 | **0** | 0 - 0 |
| **Other Parties** | 0.0% | 0.0 | **0** | 0 - 0 |

![Projected Seat Distribution](assets/election_forecast.png)

### Key Analytical Takeaways
* **Threshold Stability:** All 11 leading parties clear the 3.25% electoral threshold in **100%** of Monte Carlo simulations.
* **High-Risk Contenders:** *Reservists* clears the threshold in only **6.4%** of simulated scenarios (95% CI: `0 - 4`), while *Amcha Yisrael* passes in just **0.2%**.
* **Surplus-Vote Sensitivity:** Mid-sized parties (*Otzma Yehudit*, *Shas*, *Democrats*) exhibit a +/- 1 seat variance driven by stochastic shifts in two-tier Bader-Ofer remainder allocations.

---

## Data Sourcing & Sample Size Rationale

Before building the predictive pipeline, multiple candidate data sources were evaluated against real-world operational constraints (zero primary-data collection budget, strict requirement for verifiable institutional sources, and high-frequency temporal signal):

1. **National Census & Demographic Data (Rejected):** Offers high demographic granularity, but lacks real-time voter intent and cannot capture rapid campaign momentum or newly formed political lists.
2. **Historical Election Results (Rejected):** Due to frequent party splits, mergers, and shifting political alignments in Israel, past election baselines introduce severe structural drift.
3. **Unofficial / Social Media Polls (Rejected):** Prone to severe self-selection bias, unverified sampling frames, and lack of methodological transparency.
4. **Official Central Elections Committee Poll Filings (Selected):** Under Israeli election law, polling institutes must file standardized methodological reports (sample size, margin of error, fieldwork dates, and exact raw distributions) with the Central Elections Committee.

### Why N = 36 Polls? (Window & Marginal Utility Trade-off)
Following preliminary exploratory runs, the dataset was scoped to **36 official PDF filings** covering the final **3 - 3.5 weeks (25 days)** prior to election day based on three statistical considerations:
* **Statistical Sufficiency (n >= 30):** Exceeds the standard academic threshold for sample-mean convergence and variance stabilization without over-smoothing recent political shifts.
* **Temporal Decay Diminishing Returns:** Because the model applies an exponential time-decay function ($t_{1/2} = 14\text{ days}$), polls older than ~3.5 weeks carry negligible marginal weight, meaning additional older filings add extraction overhead without meaningfully improving forecast accuracy.
* **Complete Coverage:** Captures the entirety of official institutional polls published during the decisive final stretch of the campaign.

**Data Extraction & Engineering Pipeline:**
All 36 official poll reports were sourced directly from the [Israeli Central Elections Committee Official Registry](https://www.gov.il/he/Departments/DynamicCollectors/knesset_election_polls_26?skip=30&Knesset_26=1&date_the_survey_from=2026-10-11). Because these filings are published as unstructured PDF documents with varying layouts across polling institutes, an automated LLM-assisted extraction pipeline was used to parse key fields (pollster, publisher, fieldwork dates, sample size, margin of error, and party vote shares) into a structured tabular format. Every extracted record underwent manual validation against the original PDF filings to eliminate parsing errors. Finally, non-independent lists (such as *Blue and White*) were removed, and party shares were re-normalized to 100% per poll to construct `polls_dataset.csv`.

---

## Statistical Methodology & Pipeline

### 1. Dual-Dimensional Poll Weighting
Rather than treating all polls equally, each poll $i$ is assigned a normalized weight $w_i$ combining temporal recency and statistical precision:

$$w_i^{\text{raw}} = \exp\left(-\frac{\ln(2)}{t_{1/2}} \cdot \Delta t_i\right) \times \sqrt{N_i}$$

* **Exponential Time-Decay ($t_{1/2} = 14\text{ days}$):** Prioritizes recent shifts in public opinion while retaining historical stability across the 25-day window.
* **Sample-Size Scaling ($\sqrt{N_i}$):** Weights polls inversely proportional to their theoretical standard error, preventing single massive-sample polls from overwhelming consensus estimates.

### 2. Electoral Threshold & Two-Tier Bader-Ofer Allocation
* **3.25% Legal Threshold:** Parties below 3.25% of the weighted national vote are eliminated, and remaining vote shares are re-normalized across the 120 Knesset seats.
* **Surplus-Vote Agreements (Bader-Ofer):** Implements the 5 official surplus-vote agreements (*Likud - Religious Zionism*, *Yachad - Yisrael Beytenu*, *Yashar - Democrats*, *Shas - JUT*, *Joint List - Ra'am*). Remainder seats are allocated iteratively via the highest-averages quotient $V / (S + 1)$, first across paired blocs and standalone lists, and subsequently within each paired bloc.

### 3. Stochastic Uncertainty Modeling (Monte Carlo)
To account for sampling error and threshold cliff effects, the model executes **1,000 Monte Carlo simulations**:
1. Derives each poll's standard error from its reported margin of error ($\text{SE}_i = \text{MoE}_i / 1.96$).
2. Perturbs every party's vote share per poll with Gaussian noise $\mathcal{N}(0, \text{SE}_i)$, clips at zero, and re-normalizes to 100%.
3. Re-runs the weighted aggregation, 3.25% threshold filter, and Bader-Ofer seat allocation per iteration to extract empirical **95% confidence intervals** and **threshold-clearing probabilities**.

---

## Repository Structure

```text
├── data/
│   ├── polls_dataset.csv          # Cleaned & normalized dataset of 36 official polls
│   └── monte_carlo_results.csv    # Final simulation output (mean seats, 95% CI, pass probabilities)
├── src/
│   └── election_model.py          # Modular Python pipeline (weighting, Bader-Ofer, Monte Carlo)
├── assets/
│   └── election_forecast.png      # Visualization of projected seats & 95% CIs
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

---

## Quickstart

```bash
pip install -r requirements.txt
python src/election_model.py
```
