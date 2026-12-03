"""
Israeli 2026 General Election Forecasting Pipeline.

Loads 36 official pre-election polls, weights them by recency and sample size,
allocates 120 Knesset seats using the 3.25% threshold and Bader-Ofer rules,
and runs 1,000 Monte Carlo simulations to estimate 95% confidence intervals.
"""

from pathlib import Path
import numpy as np
import pandas as pd


PARTIES = [
    "Likud",
    "Yashar",
    "Yachad",
    "Democrats",
    "Yisrael_Beytenu",
    "Otzma_Yehudit",
    "Shas",
    "JUT",
    "Joint_List",
    "Raam",
    "Religious_Zionism",
    "Reservists",
    "Amcha_Yisrael",
    "Other_Parties",
]

# Official surplus-vote agreements between party pairs
SURPLUS_AGREEMENTS = [
    ("Likud", "Religious_Zionism"),
    ("Yachad", "Yisrael_Beytenu"),
    ("Yashar", "Democrats"),
    ("Shas", "JUT"),
    ("Joint_List", "Raam"),
]

TOTAL_SEATS = 120
ELECTORAL_THRESHOLD = 3.25
HALF_LIFE_DAYS = 14.0
N_SIMULATIONS = 1000
RANDOM_SEED = 42


def load_and_normalize_polls(filepath: str) -> pd.DataFrame:
    """Load the poll CSV and re-normalize party vote shares to 100% per poll."""
    df = pd.read_csv(filepath)
    row_sums = df[PARTIES].sum(axis=1)
    df[PARTIES] = df[PARTIES].div(row_sums, axis=0) * 100.0
    return df


def compute_poll_weights(df: pd.DataFrame, half_life: float = HALF_LIFE_DAYS) -> np.ndarray:
    """Calculate normalized poll weights using exponential time-decay and sqrt(N)."""
    decay_rate = np.log(2.0) / half_life
    time_weights = np.exp(-decay_rate * df["days_before_elections"].values)
    sample_weights = np.sqrt(df["sample_size"].values)

    raw_weights = time_weights * sample_weights
    return raw_weights / raw_weights.sum()


def allocate_bader_ofer(vote_shares: dict[str, float]) -> dict[str, int]:
    """Allocate 120 seats under the 3.25% threshold and Bader-Ofer surplus rules."""
    seats = {party: 0 for party in PARTIES}

    # Keep only parties passing the 3.25% legal threshold
    eligible = {
        p: v for p, v in vote_shares.items()
        if v >= ELECTORAL_THRESHOLD and p != "Other_Parties"
    }
    total_eligible_votes = sum(eligible.values())
    if total_eligible_votes == 0:
        return seats

    # Initial integer seat assignment based on proportional quota
    for party, votes in eligible.items():
        seats[party] = int(np.floor((votes / total_eligible_votes) * TOTAL_SEATS))

    # Group surplus-vote partners into shared blocs
    paired_parties = set()
    blocs = []
    for p1, p2 in SURPLUS_AGREEMENTS:
        if p1 in eligible and p2 in eligible:
            blocs.append({
                "members": [p1, p2],
                "votes": eligible[p1] + eligible[p2],
                "seats": seats[p1] + seats[p2],
            })
            paired_parties.update([p1, p2])

    for party, votes in eligible.items():
        if party not in paired_parties:
            blocs.append({
                "members": [party],
                "votes": votes,
                "seats": seats[party],
            })

    # Distribute remaining seats iteratively using the V / (S + 1) quotient
    remaining_seats = TOTAL_SEATS - sum(seats.values())
    for _ in range(remaining_seats):
        best_bloc = max(blocs, key=lambda b: b["votes"] / (b["seats"] + 1))
        best_bloc["seats"] += 1

        if len(best_bloc["members"]) == 1:
            seats[best_bloc["members"][0]] += 1
        else:
            # Split the gained seat between the two agreement partners
            p1, p2 = best_bloc["members"]
            q1 = eligible[p1] / (seats[p1] + 1)
            q2 = eligible[p2] / (seats[p2] + 1)
            winner = p1 if q1 >= q2 else p2
            seats[winner] += 1

    return seats


def run_monte_carlo(
    df: pd.DataFrame,
    weights: np.ndarray,
    n_sims: int = N_SIMULATIONS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Run Monte Carlo simulations with margin-of-error noise to get 95% CIs."""
    rng = np.random.default_rng(seed)
    base_votes = df[PARTIES].values

    # Convert 95% margin of error to standard error (SE = MoE / 1.96)
    std_errors = (df["margin_of_error"].values / 1.96)[:, None]

    # Deterministic baseline forecast
    baseline_shares = dict(zip(PARTIES, weights @ base_votes))
    baseline_seats = allocate_bader_ofer(baseline_shares)

    sim_seats = np.zeros((n_sims, len(PARTIES)), dtype=int)
    sim_passed = np.zeros((n_sims, len(PARTIES)), dtype=bool)

    for i in range(n_sims):
        noise = rng.normal(loc=0.0, scale=std_errors, size=base_votes.shape)
        perturbed = np.clip(base_votes + noise, a_min=0.0, a_max=None)
        perturbed = perturbed / perturbed.sum(axis=1, keepdims=True) * 100.0

        agg_shares = dict(zip(PARTIES, weights @ perturbed))
        iter_seats = allocate_bader_ofer(agg_shares)

        for idx, party in enumerate(PARTIES):
            sim_seats[i, idx] = iter_seats[party]
            sim_passed[i, idx] = (
                agg_shares[party] >= ELECTORAL_THRESHOLD and party != "Other_Parties"
            )

    results = []
    for idx, party in enumerate(PARTIES):
        ci_low = int(np.percentile(sim_seats[:, idx], 2.5))
        ci_high = int(np.percentile(sim_seats[:, idx], 97.5))
        results.append({
            "Party": party,
            "Pass_Threshold_Prob": f"{sim_passed[:, idx].mean() * 100:.1f}%",
            "Mean_Seats": round(float(sim_seats[:, idx].mean()), 1),
            "Baseline_Seats": baseline_seats[party],
            "CI_Min": ci_low,
            "CI_Max": ci_high,
            "CI_95_Range": f"{ci_low}-{ci_high}",
        })

    results_df = pd.DataFrame(results).sort_values(
        by=["Mean_Seats", "Baseline_Seats"], ascending=False
    )
    return results_df


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "data" / "polls_dataset.csv"
    output_path = base_dir / "data" / "monte_carlo_results.csv"

    df_polls = load_and_normalize_polls(str(data_path))
    weights = compute_poll_weights(df_polls)
    results_df = run_monte_carlo(df_polls, weights)

    results_df.to_csv(output_path, index=False)
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
