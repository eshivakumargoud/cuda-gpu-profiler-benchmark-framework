import csv
import io
import shutil
import subprocess
from dataclasses import dataclass
from typing import Dict, List

DEFAULT_NCU_METRICS = [
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "dram__bytes.sum",
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "launch__registers_per_thread",
]

@dataclass
class NsightKernelProfile:
    kernel_name: str
    metrics: Dict[str, float]

class NsightOrchestrator:
    def __init__(self):
        self.ncu_bin = shutil.which("ncu")
        self.nsys_bin = shutil.which("nsys")

    def run_ncu(self, command: List[str], metrics: List[str] = None) -> List[NsightKernelProfile]:
        if not self.ncu_bin:
            raise RuntimeError("NVIDIA Nsight Compute (`ncu`) not found in PATH.")
        target_metrics = metrics or DEFAULT_NCU_METRICS
        cmd = [
            self.ncu_bin,
            "--csv",
            "--metrics", ",".join(target_metrics),
            *command,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return self._parse_ncu_csv(proc.stdout)

    def run_nsys(self, command: List[str], output_prefix: str = "nsys_trace") -> str:
        if not self.nsys_bin:
            raise RuntimeError("NVIDIA Nsight Systems (`nsys`) not found in PATH.")
        cmd = [
            self.nsys_bin,
            "profile",
            "--stats=true",
            "--force-overwrite=true",
            "-o", output_prefix,
            *command,
        ]
        subprocess.run(cmd, check=True)
        return f"{output_prefix}.nsys-rep"

    @staticmethod
    def _parse_ncu_csv(raw_stdout: str) -> List[NsightKernelProfile]:
        lines = [line for line in raw_stdout.splitlines() if not line.startswith("==")]
        reader = csv.DictReader(io.StringIO("\n".join(lines)))
        grouped: Dict[str, Dict[str, float]] = {}
        for row in reader:
            kname = row.get("Kernel Name", "unknown")
            mname = row.get("Metric Name", "")
            val_str = row.get("Metric Value", "0").replace(",", "")
            try:
                val = float(val_str)
            except ValueError:
                val = 0.0
            grouped.setdefault(kname, {})[mname] = val
        return [NsightKernelProfile(k, m) for k, m in grouped.items()]
