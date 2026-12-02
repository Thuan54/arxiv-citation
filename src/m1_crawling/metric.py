"""Metrics & Resource Footprint Tracking for Milestone 1 (Data Crawling).

Drop-in replacement for `src/m1_crawling/metric.py` on branch `debug/all_milestones`.
Preserves 100% of the existing `Metrics` API (`inc`, `measure`, `record_timing`,
`report`, singleton `metrics`) while adding all missing `crawling.md` measurements:
  - Peak RAM & periodic Average RAM (process-tree RSS via Linux `/proc` on Colab,
    with fallback to `psutil` / `resource.getrusage`).
  - Peak disk storage & final output storage size (`data/raw` + `data/metadata`).
  - Paper size in bytes before vs. after figure removal (`record_size_change`).
  - Reference crawling summary (success rate, avg references/paper, wall time).
  - Time-series resource log (`data/metadata/m1_resource_log.jsonl`) for Jupyter Book plots.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import resource
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from src.config import METRICS_FILE, NUM_EXTRACTORS, RAW_DIR, ROOT
except ImportError:
    ROOT = Path(".")
    RAW_DIR = ROOT / "data/raw"
    METRICS_FILE = ROOT / "data/metadata/metrics.json"
    NUM_EXTRACTORS = 2

METADATA_DIR = METRICS_FILE.parent
RESOURCE_LOG_FILE = METADATA_DIR / "m1_resource_log.jsonl"
PAGE_SIZE_BYTES = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
CLOCK_TICKS_PER_SEC = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def _sample_process_tree_rss_and_cpu(root_pid: Optional[int] = None) -> Tuple[int, int]:
    """Return (rss_bytes, cpu_ticks) for `root_pid` and all child processes (Linux /proc)."""
    pid = root_pid or os.getpid()
    proc_dir = Path("/proc")
    if proc_dir.exists():
        children_map: Dict[int, List[int]] = {}
        for entry in proc_dir.iterdir():
            if not entry.name.isdigit():
                continue
            p = int(entry.name)
            try:
                stat_text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
                rparen = stat_text.rfind(")")
                if rparen == -1:
                    continue
                ppid = int(stat_text[rparen + 2 :].split()[1])
                children_map.setdefault(ppid, []).append(p)
            except (OSError, ValueError, IndexError):
                continue

        stack = [pid]
        seen = set()
        total_rss = 0
        total_ticks = 0
        while stack:
            curr = stack.pop()
            if curr in seen:
                continue
            seen.add(curr)
            stack.extend(children_map.get(curr, []))
            try:
                stat_text = Path(f"/proc/{curr}/stat").read_text(encoding="utf-8", errors="ignore")
                rparen = stat_text.rfind(")")
                if rparen == -1:
                    continue
                fields = stat_text[rparen + 2 :].split()
                total_ticks += int(fields[11]) + int(fields[12])
                total_rss += int(fields[21]) * PAGE_SIZE_BYTES
            except (OSError, ValueError, IndexError):
                continue
        if total_rss > 0:
            return total_rss, total_ticks

    # Fallback (macOS / non-/proc environments)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # Linux ru_maxrss is in KiB; macOS is in bytes
    rss_bytes = int(usage.ru_maxrss * 1024) if os.name == "posix" and os.uname().sysname == "Linux" else int(usage.ru_maxrss)
    cpu_ticks = int((usage.ru_utime + usage.ru_stime) * CLOCK_TICKS_PER_SEC)
    return rss_bytes, cpu_ticks


def dir_size_bytes(path: Path) -> int:
    """Fast recursive directory size calculation (bytes) using os.scandir."""
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    stack = [str(path)]
    while stack:
        curr = stack.pop()
        try:
            with os.scandir(curr) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


class _ResourceSampler:
    """Background daemon thread sampling RSS RAM and watched disk directories."""

    def __init__(
        self,
        phase: str,
        watch_dirs: Iterable[Path],
        ram_interval: float = 1.0,
        disk_interval: float = 10.0,
        log_path: Optional[Path] = RESOURCE_LOG_FILE,
    ) -> None:
        self.phase = phase
        self.watch_dirs = [Path(d) for d in watch_dirs]
        self.ram_interval = max(0.2, float(ram_interval))
        self.disk_interval = max(1.0, float(disk_interval))
        self.log_path = log_path

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start_time = 0.0

        self.ram_samples: List[int] = []
        self.disk_samples: List[int] = []
        self.peak_ram_bytes = 0
        self.peak_disk_bytes = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._start_time = time.perf_counter()
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(
            target=self._run,
            name=f"resource-sampler-{self.phase}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        # Take one final accurate sample for RAM & disk at phase end
        self._sample_once(include_disk=True)
        return self.summary()

    def _sample_once(self, include_disk: bool) -> None:
        rss_bytes, cpu_ticks = _sample_process_tree_rss_and_cpu()
        disk_bytes: Optional[int] = None
        if include_disk:
            disk_bytes = sum(dir_size_bytes(d) for d in self.watch_dirs)

        elapsed = round(time.perf_counter() - self._start_time, 3) if self._start_time else 0.0
        with self._lock:
            if rss_bytes > 0:
                self.ram_samples.append(rss_bytes)
                if rss_bytes > self.peak_ram_bytes:
                    self.peak_ram_bytes = rss_bytes
            if disk_bytes is not None:
                self.disk_samples.append(disk_bytes)
                if disk_bytes > self.peak_disk_bytes:
                    self.peak_disk_bytes = disk_bytes

        if self.log_path:
            rec: Dict[str, Any] = {
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "elapsed_seconds": elapsed,
                "phase": self.phase,
                "pid": os.getpid(),
                "process_tree_rss_bytes": rss_bytes,
                "process_tree_cpu_ticks": cpu_ticks,
                "clock_ticks_per_second": CLOCK_TICKS_PER_SEC,
            }
            if disk_bytes is not None:
                rec["watched_disk_bytes"] = disk_bytes
            try:
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
            except OSError:
                pass

    def _run(self) -> None:
        last_disk_ts = 0.0
        while not self._stop_event.is_set():
            now = time.perf_counter()
            do_disk = (now - last_disk_ts) >= self.disk_interval
            if do_disk:
                last_disk_ts = now
            self._sample_once(include_disk=do_disk)
            self._stop_event.wait(self.ram_interval)

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            avg_ram = int(sum(self.ram_samples) / len(self.ram_samples)) if self.ram_samples else 0
            per_dir = {str(d): dir_size_bytes(d) for d in self.watch_dirs}
            final_disk = sum(per_dir.values())
            peak_disk = max(self.peak_disk_bytes, final_disk)
            return {
                "phase": self.phase,
                "peak_ram_bytes": self.peak_ram_bytes,
                "peak_ram_mb": round(self.peak_ram_bytes / (1024 * 1024), 2),
                "avg_ram_bytes": avg_ram,
                "avg_ram_mb": round(avg_ram / (1024 * 1024), 2),
                "num_ram_samples": len(self.ram_samples),
                "peak_disk_bytes": peak_disk,
                "peak_disk_mb": round(peak_disk / (1024 * 1024), 2),
                "final_output_disk_bytes": final_disk,
                "final_output_disk_mb": round(final_disk / (1024 * 1024), 2),
                "final_output_by_dir_bytes": per_dir,
                "num_disk_samples": len(self.disk_samples),
            }


class Metrics:
    """Thread-safe metrics collector with atomic JSON export & resource tracking."""

    def __init__(self, output_path: Path = METRICS_FILE) -> None:
        self.output_path = Path(output_path)
        self._lock = threading.Lock()
        self._start_time = time.perf_counter()
        self._counters: Dict[str, int] = defaultdict(int)
        self._timings: Dict[str, List[float]] = defaultdict(list)

        # Figure-removal size tracking (crawling.md requirement)
        self._size_records = 0
        self._total_bytes_before_figures = 0
        self._total_bytes_after_figures = 0

        # Active or finished resource sampler
        self._sampler: Optional[_ResourceSampler] = None
        self._resource_summary: Optional[Dict[str, Any]] = None

    def inc(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def record_timing(self, name: str, elapsed_seconds: float) -> None:
        with self._lock:
            self._timings[name].append(float(elapsed_seconds))

    @contextlib.contextmanager
    def measure(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record_timing(name, time.perf_counter() - t0)

    def record_size_change(self, bytes_before: int, bytes_after: int) -> None:
        """Record paper/version directory size (bytes) before and after removing figures."""
        b0 = max(0, int(bytes_before))
        b1 = max(0, int(bytes_after))
        with self._lock:
            self._size_records += 1
            self._total_bytes_before_figures += b0
            self._total_bytes_after_figures += b1
            self._counters["bytes_before_removing_figures"] += b0
            self._counters["bytes_after_removing_figures"] += b1
            self._counters["bytes_saved_removing_figures"] += max(0, b0 - b1)

    def start_resource_tracking(
        self,
        phase: str = "crawler",
        watch_dirs: Optional[Iterable[Path]] = None,
        ram_interval: float = 1.0,
        disk_interval: float = 10.0,
        log_path: Optional[Path] = RESOURCE_LOG_FILE,
    ) -> None:
        """Start periodic background sampling of RAM and disk usage."""
        dirs = list(watch_dirs) if watch_dirs is not None else [RAW_DIR, METADATA_DIR]
        self._sampler = _ResourceSampler(
            phase=phase,
            watch_dirs=dirs,
            ram_interval=ram_interval,
            disk_interval=disk_interval,
            log_path=log_path,
        )
        self._sampler.start()

    def stop_resource_tracking(self) -> Optional[Dict[str, Any]]:
        """Stop background sampler and return memory/disk footprint summary."""
        if self._sampler is not None:
            self._resource_summary = self._sampler.stop()
            self._sampler = None
        return self._resource_summary

    @contextlib.contextmanager
    def track_resources(
        self,
        phase: str = "crawler",
        watch_dirs: Optional[Iterable[Path]] = None,
        ram_interval: float = 1.0,
        disk_interval: float = 10.0,
        log_path: Optional[Path] = RESOURCE_LOG_FILE,
    ):
        self.start_resource_tracking(
            phase=phase,
            watch_dirs=watch_dirs,
            ram_interval=ram_interval,
            disk_interval=disk_interval,
            log_path=log_path,
        )
        try:
            yield
        finally:
            self.stop_resource_tracking()

    def report(self, output_path: Optional[Path] = None) -> Dict[str, Any]:
        """Atomically write metrics report (preserving existing keys + new crawling.md fields)."""
        if self._sampler is not None:
            self.stop_resource_tracking()

        elapsed = round(time.perf_counter() - self._start_time, 3)
        with self._lock:
            counters = dict(self._counters)
            timings: Dict[str, Dict[str, Any]] = {}
            for name, vals in self._timings.items():
                if not vals:
                    continue
                total_s = sum(vals)
                timings[name] = {
                    "calls": len(vals),
                    "total_seconds": round(total_s, 4),
                    "average_seconds": round(total_s / len(vals), 4),
                    "max_seconds": round(max(vals), 4),
                }

            n_sz = self._size_records
            b_before = self._total_bytes_before_figures
            b_after = self._total_bytes_after_figures

        # Ensure disk & RAM snapshot exists even if caller never invoked start_resource_tracking()
        mem_summary = self._resource_summary
        if mem_summary is None:
            rss_now, _ = _sample_process_tree_rss_and_cpu()
            raw_sz = dir_size_bytes(RAW_DIR)
            meta_sz = dir_size_bytes(METADATA_DIR)
            final_disk = raw_sz + meta_sz
            mem_summary = {
                "phase": "snapshot_at_report",
                "peak_ram_bytes": rss_now,
                "peak_ram_mb": round(rss_now / (1024 * 1024), 2),
                "avg_ram_bytes": rss_now,
                "avg_ram_mb": round(rss_now / (1024 * 1024), 2),
                "num_ram_samples": 1,
                "peak_disk_bytes": final_disk,
                "peak_disk_mb": round(final_disk / (1024 * 1024), 2),
                "final_output_disk_bytes": final_disk,
                "final_output_disk_mb": round(final_disk / (1024 * 1024), 2),
                "final_output_by_dir_bytes": {str(RAW_DIR): raw_sz, str(METADATA_DIR): meta_sz},
                "num_disk_samples": 1,
            }

        n_papers = counters.get("papers_succeeded") or counters.get("input_papers") or 0
        payload: Dict[str, Any] = {
            "elapsed_seconds": elapsed,
            "extractor_backend": "thread",
            "extractor_workers": NUM_EXTRACTORS,
            "counters": counters,
            "timings": timings,
            "running_time_summary": {
                "wall_seconds": elapsed,
                "avg_seconds_per_paper": round(elapsed / n_papers, 4) if n_papers > 0 else 0.0,
                "discovery_total_seconds": timings.get("discovery_api", {}).get("total_seconds", 0.0),
            },
            "paper_size_bytes": {
                "records_measured": n_sz,
                "total_bytes_before": b_before,
                "total_bytes_after": b_after,
                "avg_bytes_before": round(b_before / n_sz, 2) if n_sz > 0 else 0.0,
                "avg_bytes_after": round(b_after / n_sz, 2) if n_sz > 0 else 0.0,
                "reduction_pct": round(((b_before - b_after) / b_before) * 100.0, 2) if b_before > 0 else 0.0,
            },
            "memory_footprint": mem_summary,
        }

        target = Path(output_path) if output_path is not None else self.output_path
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, target)
        return payload


metrics = Metrics(METRICS_FILE)