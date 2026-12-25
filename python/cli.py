import argparse
import sys
from profiler.regression import compare_runs
from profiler.report_gen import generate_html_report
from profiler.nsight_runner import NsightOrchestrator

def main():
    parser = argparse.ArgumentParser(description="CUDA Profiler & Regression CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    cmp_p = sub.add_parser("compare", help="Compare baseline and candidate JSON benchmarks")
    cmp_p.add_argument("--baseline", required=True)
    cmp_p.add_argument("--candidate", required=True)
    cmp_p.add_argument("--threshold", type=float, default=5.0)
    cmp_p.add_argument("--report", default="regression_report.html")

    ncu_p = sub.add_parser("ncu", help="Profile executable with Nsight Compute")
    ncu_p.add_argument("binary", nargs=argparse.REMAINDER)

    args = parser.parse_args()
    if args.cmd == "compare":
        items = compare_runs(args.baseline, args.candidate, args.threshold)
        generate_html_report(items, args.report)
        regressed = [i for i in items if i.status == "REGRESSED"]
        for i in items:
            print(f"{i.kernel_name:28s} | {i.baseline_ms:.4f} -> {i.candidate_ms:.4f} ms ({i.delta_pct:+.2f}%) | {i.status}")
        print(f"HTML report written to {args.report}")
        if regressed:
            sys.exit(1)
    elif args.cmd == "ncu":
        orch = NsightOrchestrator()
        profiles = orch.run_ncu(args.binary)
        for p in profiles:
            print(p.kernel_name, p.metrics)

if __name__ == "__main__":
    main()
