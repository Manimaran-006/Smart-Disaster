import numpy as np
import pandas as pd

def create_benchmark_dataset(filename: str = "disaster_relief_dataset.csv", n_samples: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    disaster_types = ["Flood", "Earthquake", "Cyclone", "Fire", "Landslide"]
    resource_map = {
        "Flood": ["Food & Water", "Medical", "Rescue & Shelter"],
        "Earthquake": ["Rescue & Shelter", "Medical", "Food & Water"],
        "Cyclone": ["Food & Water", "Rescue & Shelter", "Medical"],
        "Fire": ["Medical", "Rescue & Shelter"],
        "Landslide": ["Rescue & Shelter", "Medical"],
    }

    records = []
    for i in range(1, n_samples + 1):
        dtype = rng.choice(disaster_types, p=[0.30, 0.20, 0.22, 0.15, 0.13])

        threat = np.clip(rng.beta(2.2, 2.0), 0.05, 0.99)
        affected_pop = int(rng.integers(50, 25000))
        affected_norm = np.clip(np.log1p(affected_pop) / np.log1p(25000), 0.05, 0.99)
        vulnerability = np.clip(rng.beta(2.0, 2.2), 0.05, 0.99)
        urgency_hrs = round(float(rng.uniform(0.5, 48.0)), 1)
        urgency_norm = np.clip(1.0 - (urgency_hrs / 48.0), 0.05, 0.99)

        # Domain weighted composite index (40% Threat, 25% Affected, 20% Vulnerability, 15% Urgency)
        domain_score = 100.0 * (
            0.40 * threat + 0.25 * affected_norm + 0.20 * vulnerability + 0.15 * urgency_norm
        )

        # Non-linear compound risk boost (when high threat coincides with high vulnerability/urgency)
        interaction_boost = 7.5 * (threat * vulnerability) + 3.0 * (threat * urgency_norm)
        true_latent = domain_score + interaction_boost + rng.normal(0, 2.2)

        if true_latent >= 78.0:
            gt_tier = "Critical"
        elif true_latent >= 58.0:
            gt_tier = "High"
        elif true_latent >= 38.0:
            gt_tier = "Medium"
        else:
            gt_tier = "Low"

        req_res = rng.choice(resource_map[dtype])
        req_qty = int(np.clip(round((affected_pop / 450.0) + rng.integers(5, 25)), 5, 95))

        records.append({
            "incident_id": f"INC-{i:03d}",
            "disaster_type": dtype,
            "threat_level": round(float(threat), 3),
            "affected_population": affected_pop,
            "affected_norm": round(float(affected_norm), 3),
            "vulnerability_index": round(float(vulnerability), 3),
            "time_urgency_hrs": urgency_hrs,
            "urgency_norm": round(float(urgency_norm), 3),
            "domain_priority_score": round(float(domain_score), 2),
            "required_resource": req_res,
            "required_qty": req_qty,
            "ground_truth_severity": gt_tier,
        })

    df = pd.DataFrame(records)
    df.to_csv(filename, index=False)
    return df

if __name__ == "__main__":
    df = create_benchmark_dataset()
    print(f"Generated {len(df)} records -> disaster_relief_dataset.csv")
    print(df["ground_truth_severity"].value_counts())