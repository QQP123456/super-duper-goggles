"""Owned subprocesses, stage budgets and cancellation through one testable seam."""
import os
from pathlib import Path
import subprocess
import time


class StageRunner:
    def __init__(self, deadline=None, popen=None):
        self.deadline = deadline
        self.popen = popen or subprocess.Popen
        self.owned = []

    def remaining(self, seconds):
        value = float(seconds)
        if self.deadline is not None:
            value = min(value, self.deadline - time.monotonic())
        if value <= 0:
            raise TimeoutError('total run deadline exceeded')
        return value

    def own(self, process):
        self.owned.append(process)
        return process

    def stop(self, process):
        if process.poll() is not None:
            return
        if os.name == 'nt':
            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if process.poll() is None:
            process.kill()
        process.wait()

    def run(self, cmd, log_path, timeout, env=None):
        start = time.monotonic()
        with Path(log_path).open('wb') as stream:
            process = self.own(self.popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env))
            try:
                return process.wait(timeout=self.remaining(timeout)), False, time.monotonic() - start
            except subprocess.TimeoutExpired:
                self.stop(process)
                return process.returncode, True, time.monotonic() - start
            finally:
                # Includes KeyboardInterrupt and exceptions, not just timeout.
                self.stop(process)

    def close(self):
        for process in reversed(self.owned):
            self.stop(process)
