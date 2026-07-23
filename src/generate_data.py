# Generates the sample datasource for the Supply Chain Risk project.
# SYNTHETIC / DEMO data, fixed seed 42. One row = one supplier delivering on
# one lane (origin region -> destination region) during 2024.

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N = 250
OUT_FILE = Path(__file__).parents[1] / "data" / "supply_chain_performance.csv"

ORIGINS = ["Asia", "Europe", "North America", "South America"]
DESTINATIONS = ["North America", "Europe", "Asia"]
CATEGORIES = ["Electronics", "Raw Materials", "Packaging", "Components", "Textiles"]


def make_dataset():
    rng = np.random.default_rng(SEED)

    supplier_id = np.arange(1, N + 1)
    origin = rng.choice(ORIGINS, N)
    destination = rng.choice(DESTINATIONS, N)
    category = rng.choice(CATEGORIES, N)
    route_distance_km = np.clip(rng.normal(6000, 3000, N), 800, 13000).round().astype(int)

    # Two hidden stories drive everything:
    # 1) reliability: some suppliers are simply unreliable
    #    (late, variable, many disruptions, more defects).
    reliability = rng.normal(0, 1, N)
    # 2) value: some suppliers are cheap and fast but lower quality,
    #    others are premium.
    premium = rng.normal(0, 1, N)

    on_time_pct = np.clip(88 + reliability * 9 - premium * 1.5, 55, 99).round(1)
    defect_rate_pct = np.clip(2.2 - reliability * 1.1 - premium * 0.7, 0.1, 9.5).round(2)
    avg_lead_days = np.clip(14 - reliability * 3 + route_distance_km / 1500, 4, 40).round(1)
    lead_variability_days = np.clip(4 - reliability * 1.8, 0.5, 12).round(1)
    disruption_events = np.clip(rng.poisson(np.maximum(0.4 - reliability * 0.6, 0.05)), 0, 8)
    monthly_volume = np.clip(rng.normal(900, 350, N), 80, 2500).round().astype(int)
    unit_cost_usd = np.clip(20 + premium * 9 + defect_rate_pct * 0.4, 5, 45).round(2)

    df = pd.DataFrame({
        "supplier_id": supplier_id,
        "origin_region": origin,
        "destination_region": destination,
        "category": category,
        "route_distance_km": route_distance_km,
        "on_time_delivery_pct": on_time_pct,
        "defect_rate_pct": defect_rate_pct,
        "avg_lead_time_days": avg_lead_days,
        "lead_time_variability_days": lead_variability_days,
        "disruption_events_last_year": disruption_events,
        "monthly_volume_units": monthly_volume,
        "unit_cost_usd": unit_cost_usd,
    })
    return df


if __name__ == "__main__":
    df = make_dataset()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)
    print(f"Created {OUT_FILE} with {len(df)} supplier-lane records and {df.shape[1]} columns.")
