"""Run the crawler while recording end-to-end time and resource usage."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time


DEFAULT_COMMAND = [sys.executable, "src/crawler.py"]
DEFAULT_METRICS_FILE = Path("data/metadata/metrics.json")
DEFAULT_MEASURE_PATHS = [Path("data")]
S2_COMMAND = [sys.executable, "src/s2_references.py"]


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _process_tree_usage(root_pid):
    parent_by_pid = {}
    rss_by_pid = {}
    cpu_ticks_by_pid = {}
    page_size = os.sysconf("SC_PAGE_SIZE")

    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue

        pid = int(entry.name)
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as process_stat:
                fields = process_stat.read().rsplit(")", 1)[1].split()
            parent_by_pid[pid] = int(fields[1])
            cpu_ticks_by_pid[pid] = int(fields[11]) + int(fields[12])

            with open(f"/proc/{pid}/statm", encoding="utf-8") as memory_stat:
                rss_pages = int(memory_stat.read().split()[1])
            rss_by_pid[pid] = rss_pages * page_size
        except FileNotFoundError:
            continue

    if root_pid not in parent_by_pid:
        return 0, 0

    descendants = {root_pid}
    for pid in parent_by_pid:
        parent = parent_by_pid[pid]
        while parent in parent_by_pid and parent not in descendants:
            parent = parent_by_pid[parent]
        if parent == root_pid or parent in descendants:
            descendants.add(pid)

    return (
        sum(rss_by_pid.get(pid, 0) for pid in descendants),
        sum(cpu_ticks_by_pid.get(pid, 0) for pid in descendants),
    )


def _allocated_size(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return 0

    allocated = getattr(info, "st_blocks", (info.st_size + 511) // 512) * 512
    if not stat.S_ISDIR(info.st_mode):
        return allocated

    for entry in os.scandir(path):
        allocated += _allocated_size(Path(entry.path))
    return allocated


def _measured_disk_bytes(paths):
    return sum(_allocated_size(path) for path in paths)


def _run_process(command, log_file, args, measured_paths, samples):
    process = subprocess.Popen(
        command,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    samples["last_cpu_ticks"] = None
    samples["last_cpu_sample"] = time.perf_counter()
    while process.poll() is None:
        memory, cpu_ticks = _process_tree_usage(process.pid)
        if memory:
            samples["memory"].append(memory)
        now = time.perf_counter()
        previous_cpu_ticks = samples["last_cpu_ticks"]
        previous_cpu_sample = samples["last_cpu_sample"]
        if previous_cpu_ticks is not None and now > previous_cpu_sample:
            elapsed = now - previous_cpu_sample
            cpu_seconds = max(cpu_ticks - previous_cpu_ticks, 0) / os.sysconf(
                "SC_CLK_TCK"
            )
            samples["cpu_percent"].append(cpu_seconds / elapsed * 100)
        samples["last_cpu_ticks"] = cpu_ticks
        samples["last_cpu_sample"] = now
        if now - samples["last_disk_sample"] >= args.disk_sample_interval:
            samples["disk"].append(_measured_disk_bytes(measured_paths))
            samples["last_disk_sample"] = now
        time.sleep(args.sample_interval)
    return process.wait()


def run_s2_passes(run_pass, max_passes):
    """Retry unresolved S2 lookups up to a finite number of passes."""
    if max_passes < 1:
        raise ValueError("max_passes must be at least one")
    results = []
    for pass_number in range(1, max_passes + 1):
        result = run_pass(pass_number)
        results.append(result)
        if result["papers_unresolved"] == 0:
            break
    return results


def summarize_pipeline_metrics(metrics_data):
    timings = metrics_data.get("timings", {})
    counters = metrics_data.get("counters", {})
    paper_timing = timings.get("paper_processing", {})
    discovery_timing = timings.get("entry_discovery", {})
    paper_count = paper_timing.get("calls", 0)
    wall_seconds = metrics_data.get("elapsed_seconds")

    return {
        "papers_discovered": counters.get("papers_discovered", 0),
        "papers_processed": paper_count,
        "paper_processing_total_seconds": paper_timing.get("total_seconds"),
        "average_seconds_per_paper": paper_timing.get("average_seconds"),
        "maximum_seconds_per_paper": paper_timing.get("max_seconds"),
        "entry_discovery_seconds": discovery_timing.get("total_seconds"),
        "pipeline_elapsed_seconds": wall_seconds,
        "papers_per_minute": (
            round(paper_count * 60 / wall_seconds, 3)
            if wall_seconds and paper_count
            else None
        ),
    }


def _load_fresh_metrics(path, previous_mtime_ns):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None

    if previous_mtime_ns is not None and info.st_mtime_ns <= previous_mtime_ns:
        return None

    with path.open(encoding="utf-8") as metrics_file:
        return json.load(metrics_file)


def _build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Run the crawler (or a command) and save a log plus a "
            "JSON performance report."
        )
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("benchmark-results"),
        help="Directory for timestamped .log and .json files.",
    )
    parser.add_argument(
        "--metrics-file",
        type=Path,
        default=DEFAULT_METRICS_FILE,
        help="Crawler metrics JSON file to include in the analysis.",
    )
    parser.add_argument(
        "--measure-path",
        type=Path,
        action="append",
        dest="measure_paths",
        help=(
            "File or directory to include in disk usage measurements. "
            "Can be repeated; defaults to data/."
        ),
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=1.0,
        help="Target interval in seconds for RAM samples.",
    )
    parser.add_argument(
        "--disk-sample-interval",
        type=float,
        default=10.0,
        help="Target interval in seconds for disk usage samples.",
    )
    parser.add_argument(
        "--s2-max-passes",
        type=int,
        default=5,
        help="Maximum number of Semantic Scholar enrichment passes.",
    )
    parser.add_argument(
        "--skip-crawler",
        action="store_true",
        help="Retry S2 references for the existing crawl without rerunning it.",
    )
    parser.add_argument(
        "--skip-s2",
        action="store_true",
        help="Benchmark only the crawler or the supplied command.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command to benchmark, after --. Defaults to src/crawler.py.",
    )
    return parser


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.sample_interval <= 0:
        parser.error("--sample-interval must be greater than zero")
    if args.disk_sample_interval <= 0:
        parser.error("--disk-sample-interval must be greater than zero")
    if args.s2_max_passes < 1:
        parser.error("--s2-max-passes must be at least one")

    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        command = DEFAULT_COMMAND

    measured_paths = [path.resolve() for path in (
        args.measure_paths or DEFAULT_MEASURE_PATHS
    )]
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    log_path = report_dir / f"{run_id}.log"
    report_path = report_dir / f"{run_id}.json"

    try:
        previous_metrics_mtime = args.metrics_file.stat().st_mtime_ns
    except FileNotFoundError:
        previous_metrics_mtime = None

    disk_samples = [_measured_disk_bytes(measured_paths)]
    started_at = _utc_now()
    started = time.perf_counter()
    samples = {
        "disk": disk_samples,
        "memory": [],
        "cpu_percent": [],
        "last_cpu_ticks": None,
        "last_cpu_sample": started,
        "last_disk_sample": started,
    }
    pass_results = []

    with log_path.open("wb") as log_file:
        exit_code = 0
        if not args.skip_crawler:
            exit_code = _run_process(
                command, log_file, args, measured_paths, samples
            )

        if exit_code == 0 and not args.skip_s2:
            def run_pass(pass_number):
                summary_path = report_dir / f"{run_id}.s2-{pass_number}.json"
                code = _run_process(
                    S2_COMMAND + ["--summary-file", str(summary_path)],
                    log_file,
                    args,
                    measured_paths,
                    samples,
                )
                if code:
                    raise subprocess.CalledProcessError(code, S2_COMMAND)
                with summary_path.open(encoding="utf-8") as summary_file:
                    result = json.load(summary_file)
                result["pass"] = pass_number
                result["summary_file"] = str(summary_path)
                return result

            try:
                pass_results = run_s2_passes(
                    run_pass, args.s2_max_passes
                )
            except subprocess.CalledProcessError as exc:
                exit_code = exc.returncode

    elapsed_seconds = time.perf_counter() - started
    completed_at = _utc_now()
    final_disk_bytes = _measured_disk_bytes(measured_paths)
    disk_samples.append(final_disk_bytes)
    pipeline_metrics = _load_fresh_metrics(
        args.metrics_file,
        previous_metrics_mtime,
    )

    report = {
        "run_id": run_id,
        "started_at": started_at,
        "completed_at": completed_at,
        "command": None if args.skip_crawler else command,
        "exit_code": exit_code,
        "success": exit_code == 0,
        "log_file": str(log_path),
        "command": command,
        "s2_command": S2_COMMAND,
        "s2_max_passes": args.s2_max_passes,
        "s2_passes": pass_results,
        "s2_papers_updated_total": sum(
            result["papers_updated"] for result in pass_results
        ),
        "s2_references_updated_total": sum(
            result.get("references_updated", 0) for result in pass_results
        ),
        "s2_unresolved_after_final_pass": (
            pass_results[-1]["papers_unresolved"] if pass_results else None
        ),
        "s2_complete": (
            pass_results[-1]["papers_unresolved"] == 0
            if pass_results else None
        ),
        "performance": {
            "end_to_end_wall_seconds": round(elapsed_seconds, 3),
            "pipeline": (
                summarize_pipeline_metrics(pipeline_metrics)
                if pipeline_metrics is not None
                else None
            ),
        },
        "resource_usage": {
            "cpu": {
                "peak_process_tree_percent_of_one_core": (
                    round(max(samples["cpu_percent"]), 2)
                    if samples["cpu_percent"]
                    else None
                ),
                "average_process_tree_percent_of_one_core": (
                    round(
                        sum(samples["cpu_percent"])
                        / len(samples["cpu_percent"]),
                        2,
                    )
                    if samples["cpu_percent"]
                    else None
                ),
                "sample_count": len(samples["cpu_percent"]),
                "target_sample_interval_seconds": args.sample_interval,
            },
            "memory": {
                "peak_process_tree_rss_bytes": (
                    max(samples["memory"]) if samples["memory"] else None
                ),
                "peak_process_tree_rss_mib": (
                    round(max(samples["memory"]) / (1024 * 1024), 2)
                    if samples["memory"]
                    else None
                ),
                "average_process_tree_rss_bytes": (
                    round(sum(samples["memory"]) / len(samples["memory"]))
                    if samples["memory"]
                    else None
                ),
                "sample_count": len(samples["memory"]),
                "target_sample_interval_seconds": args.sample_interval,
            },
            "disk": {
                "measured_paths": [str(path) for path in measured_paths],
                "peak_allocated_bytes": max(disk_samples),
                "average_allocated_bytes": round(
                    sum(disk_samples) / len(disk_samples)
                ),
                "final_allocated_bytes": final_disk_bytes,
                "sample_count": len(disk_samples),
                "target_sample_interval_seconds": args.disk_sample_interval,
            },
        },
    }

    temporary_report = report_path.with_suffix(".json.tmp")
    temporary_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary_report.replace(report_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nLog: {log_path}\nReport: {report_path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
