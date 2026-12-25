from typing import List
from .regression import RegressionItem

def generate_html_report(items: List[RegressionItem], output_html: str):
    rows_html = []
    for item in items:
        color = "#d9534f" if item.status == "REGRESSED" else ("#28a745" if item.status == "IMPROVED" else "#555")
        rows_html.append(f"""
        <tr>
            <td>{item.kernel_name}</td>
            <td>{item.baseline_ms:.4f} ms</td>
            <td>{item.candidate_ms:.4f} ms</td>
            <td style="color:{color}; font-weight:bold;">{item.delta_pct:+.2f}%</td>
            <td>{item.baseline_bw_gbps:.2f} GB/s</td>
            <td>{item.candidate_bw_gbps:.2f} GB/s</td>
            <td style="color:{color}; font-weight:bold;">{item.status}</td>
        </tr>
        """)

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>CUDA Kernel Performance Regression Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 2rem; color: #222; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 1rem; }}
th, td {{ border: 1px solid #ddd; padding: 10px 12px; text-align: right; }}
th {{ background-color: #1f2937; color: #fff; }}
td:first-child, th:first-child {{ text-align: left; }}
</style>
</head>
<body>
<h2>CUDA GPU Kernel Benchmark & Regression Report</h2>
<table>
<thead>
<tr>
<th>Kernel Name</th>
<th>Baseline Latency</th>
<th>Candidate Latency</th>
<th>Latency Delta</th>
<th>Baseline BW</th>
<th>Candidate BW</th>
<th>Status</th>
</tr>
</thead>
<tbody>
{''.join(rows_html)}
</tbody>
</table>
</body>
</html>
"""
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html)
