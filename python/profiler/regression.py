import json
import math
from dataclasses import dataclass
from typing import Dict, List

@dataclass
class RegressionItem:
    kernel_name: str
    baseline_ms: float
    candidate_ms: float
    delta_pct: float
    baseline_bw_gbps: float
    candidate_bw_gbps: float
    status: str  # "IMPROVED", "REGRESSED", "STABLE"

def compare_runs(baseline_path: str, candidate_path: str, threshold_pct: float = 5.0) -> List[RegressionItem]:
    with open(baseline_path, "r") as f:
        base_data = json.load(f)
    with open(candidate_path, "r") as f:
        cand_data = json.load(f)

    base_map: Dict[str, dict] = {b["name"]: b for b in base_data["benchmarks"]}
    results: List[RegressionItem] = []

    for cand in cand_data["benchmarks"]:
        name = cand["name"]
        if name not in base_map:
            continue
        base = base_map[name]
        b_lat = base["mean_latency_ms"]
        c_lat = cand["mean_latency_ms"]
        delta_pct = ((c_lat - b_lat) / b_lat) * 100.0 if b_lat > 0 else 0.0

        if delta_pct > threshold_pct:
            status = "REGRESSED"
        elif delta_pct < -threshold_pct:
            status = "IMPROVED"
        else:
            status = "STABLE"

        results.append(RegressionItem(
            kernel_name=name,
            baseline_ms=b_lat,
            candidate_ms=c_lat,
            delta_pct=delta_pct,
            baseline_bw_gbps=base["achieved_bandwidth_gbps"],
            candidate_bw_gbps=cand["achieved_bandwidth_gbps"],
            status=status,
        ))
    return results
