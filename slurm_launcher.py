import os
import re
import shlex
import subprocess
import time
from threading import Lock
from typing import Optional

from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.launcher import Launcher, LauncherRunStatus


class SlurmLauncher(Launcher):
    def __init__(
        self,
        script: str,
        sbatch_options: str = "",
        venv_path: Optional[str] = None,
        launch_once: bool = False,
        poll_interval: float = 10.0,
        shutdown_timeout: float = 0.0,
        log_dir: str = "sbatch_logs",
    ):
        super().__init__()
        self._script = script
        self._sbatch_options = sbatch_options
        self._venv_path = venv_path
        self._launch_once = launch_once
        self._poll_interval = poll_interval
        self._shutdown_timeout = shutdown_timeout
        self._log_dir = log_dir

        self._app_dir = None
        self._job_id: Optional[str] = None
        self._sbatch_script_path: Optional[str] = None
        self._lock = Lock()
        self._first_launch = True

    def initialize(self, fl_ctx: FLContext):
        self._app_dir = self.get_app_dir(fl_ctx)
        self._sbatch_script_path = os.path.join(self._app_dir, "_sbatch_run.sh")

    def finalize(self, fl_ctx: FLContext) -> None:
        if self._launch_once and self._job_id:
            self._cancel_job()

    def launch_task(self, task_name: str, shareable: Shareable, fl_ctx: FLContext, abort_signal: Signal) -> bool:
        with self._lock:
            if self._launch_once and not self._first_launch:
                return True
            if self._job_id:
                self._cancel_job()

            self._write_sbatch_script(task_name)
            self._submit_job()
            self._first_launch = False
            return True

    def stop_task(self, task_name: str, fl_ctx: FLContext, abort_signal: Signal) -> None:
        if not self._launch_once:
            self._cancel_job()

    def check_run_status(self, task_name: str, fl_ctx: FLContext) -> str:
        with self._lock:
            if not self._job_id:
                return LauncherRunStatus.NOT_RUNNING

            state = self._get_job_state()
            if state == "PENDING" or state == "RUNNING" or state == "SUSPENDED":
                return LauncherRunStatus.RUNNING
            elif state == "COMPLETED":
                self._job_id = None
                return LauncherRunStatus.COMPLETE_SUCCESS
            elif state == "TIMEOUT":
                self._job_id = None
                return LauncherRunStatus.COMPLETE_FAILED
            elif state == "CANCELLED":
                self._job_id = None
                return LauncherRunStatus.COMPLETE_FAILED
            elif state == "FAILED" or state == "NODE_FAIL" or state == "PREEMPTED":
                self._job_id = None
                return LauncherRunStatus.COMPLETE_FAILED
            elif state == "" or state is None:
                return LauncherRunStatus.NOT_RUNNING
            else:
                self._job_id = None
                return LauncherRunStatus.COMPLETE_FAILED

    def _write_sbatch_script(self, task_name: str):
        parts = shlex.split(self._script)
        command = parts[0] if parts else "python3"
        script_and_args = shlex.join(parts[1:]) if len(parts) > 1 else ""

        # Extract the module path (e.g. "custom/client.py") and the script args
        # When coming from FedAvgRecipe, the script is like "python3 -u custom/client.py --batch_size 16"
        # The SubprocessLauncher receives script + args concatenated
        remaining = []
        in_script = False
        script_path = ""
        script_args = ""
        for p in parts[1:]:
            if not in_script:
                if p == "-u" or p == "-m" or p.startswith("-"):
                    continue
                script_path = p
                in_script = True
            else:
                remaining.append(p)
        if remaining:
            script_args = shlex.join(remaining)

        log_dir = os.path.join(self._app_dir, self._log_dir)
        os.makedirs(log_dir, exist_ok=True)

        lines = ["#!/bin/bash"]
        lines.append(f"#SBATCH --job-name=nvflare-{task_name}")
        lines.append(f"#SBATCH --output={log_dir}/%x_%j.out")
        lines.append(f"#SBATCH --error={log_dir}/%x_%j.err")
        if self._sbatch_options:
            lines.append(f"#SBATCH {self._sbatch_options}")

        if self._venv_path:
            lines.append(f"source {self._venv_path}/bin/activate")

        lines.append("export CLIENT_API_TYPE=EX_PROCESS_API")
        lines.append(f"export PYTHONUNBUFFERED=1")
        lines.append(f"cd {self._app_dir}")
        if script_path:
            lines.append(f"{command} -u {script_path} {script_args}")
        else:
            lines.append(f"{command} {' '.join(parts[1:])}")

        content = "\n".join(lines) + "\n"

        with open(self._sbatch_script_path, "w") as f:
            f.write(content)
        os.chmod(self._sbatch_script_path, 0o755)

    def _submit_job(self):
        result = subprocess.run(
            ["sbatch", self._sbatch_script_path],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"sbatch submission failed (rc={result.returncode}): {result.stderr.strip()}"
            )
        job_id = self._parse_job_id(result.stdout)
        if not job_id:
            raise RuntimeError(f"Could not parse job ID from sbatch output: {result.stdout.strip()}")
        self._job_id = job_id
        self.logger.info(f"Submitted sbatch job {self._job_id}")

    @staticmethod
    def _parse_job_id(output: str) -> Optional[str]:
        m = re.search(r"Submitted batch job (\d+)", output)
        return m.group(1) if m else None

    def _get_job_state(self) -> Optional[str]:
        try:
            # Check squeue first (running/pending)
            result = subprocess.run(
                ["squeue", "-j", self._job_id, "-o", "%T", "--noheader"],
                capture_output=True, text=True, timeout=30,
            )
            state = result.stdout.strip()
            if state:
                return state
            # Not in squeue, check sacct (completed/failed/cancelled)
            result = subprocess.run(
                ["sacct", "-j", self._job_id, "--format=State", "--noheader", "-P", "--delimiter=|"],
                capture_output=True, text=True, timeout=30,
            )
            lines = [l.strip() for l in result.stdout.strip().split("\n") if l.strip()]
            if lines:
                return lines[0].split("|")[0].strip()
            return None
        except Exception:
            return None

    def _cancel_job(self):
        if not self._job_id:
            return
        try:
            subprocess.run(["scancel", self._job_id], capture_output=True, timeout=30)
            self.logger.info(f"Cancelled sbatch job {self._job_id}")
        except Exception:
            pass
        self._job_id = None
