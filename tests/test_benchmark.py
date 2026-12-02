from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import benchmark
from benchmark import run_s2_passes, summarize_pipeline_metrics


class BenchmarkTest(unittest.TestCase):
    def test_process_sampling_records_raw_cpu_and_memory(self):
        class RecordingStream(io.StringIO):
            def __init__(self):
                super().__init__()
                self.flush_count = 0

            def flush(self):
                self.flush_count += 1
                super().flush()

        class FakeProcess:
            pid = 123

            def __init__(self):
                self.poll_count = 0

            def poll(self):
                self.poll_count += 1
                return None if self.poll_count < 3 else 0

            def wait(self):
                return 0

        samples = {
            "disk": [],
            "last_disk_sample": 0,
            "started": 0,
        }
        resource_file = RecordingStream()

        with (
            patch.object(benchmark.subprocess, "Popen", return_value=FakeProcess()),
            patch.object(
                benchmark,
                "_process_tree_usage",
                side_effect=[(1024, 10), (2048, 20)],
            ),
            patch.object(
                benchmark.time,
                "perf_counter",
                side_effect=[1.0, 2.0],
            ),
            patch.object(benchmark.time, "sleep"),
        ):
            result = benchmark._run_process(
                ["command"],
                None,
                resource_file,
                "crawler",
                SimpleNamespace(sample_interval=0.1, disk_sample_interval=99),
                [],
                samples,
            )

        self.assertEqual(result, 0)
        rows = [json.loads(line) for line in resource_file.getvalue().splitlines()]
        self.assertEqual(resource_file.flush_count, 2)
        self.assertEqual(len(rows), 2)
        self.assertNotIn("pid", rows[0])
        self.assertEqual(rows[0]["process_tree_cpu_ticks"], 10)
        self.assertEqual(rows[1]["process_tree_cpu_ticks"], 20)
        self.assertEqual(rows[1]["process_tree_rss_bytes"], 2048)
        self.assertEqual(
            rows[1]["clock_ticks_per_second"],
            os.sysconf("SC_CLK_TCK"),
        )
        self.assertEqual(rows[1]["phase"], "crawler")

    def test_summarizes_paper_and_discovery_timings(self):
        result = summarize_pipeline_metrics(
            {
                "elapsed_seconds": 120,
                "counters": {"papers_discovered": 12},
                "timings": {
                    "paper_processing": {
                        "calls": 10,
                        "total_seconds": 50,
                        "average_seconds": 5,
                        "max_seconds": 9,
                    },
                    "entry_discovery": {"total_seconds": 30},
                },
            }
        )

        self.assertEqual(result["papers_discovered"], 12)
        self.assertEqual(result["papers_processed"], 10)
        self.assertEqual(result["paper_processing_total_seconds"], 50)
        self.assertEqual(result["average_seconds_per_paper"], 5)
        self.assertEqual(result["maximum_seconds_per_paper"], 9)
        self.assertEqual(result["entry_discovery_seconds"], 30)
        self.assertEqual(result["papers_per_minute"], 5)

    def test_missing_papers_do_not_produce_a_throughput_rate(self):
        result = summarize_pipeline_metrics({"elapsed_seconds": 0})

        self.assertEqual(result["papers_discovered"], 0)
        self.assertEqual(result["papers_processed"], 0)
        self.assertIsNone(result["papers_per_minute"])

    def test_s2_passes_stop_when_all_papers_are_enriched(self):
        results = iter(
            [
                {"papers_updated": 4, "papers_unresolved": 2},
                {"papers_updated": 2, "papers_unresolved": 0},
            ]
        )
        calls = []

        def run_pass(pass_number):
            calls.append(pass_number)
            return next(results)

        passes = run_s2_passes(run_pass, max_passes=5)

        self.assertEqual(calls, [1, 2])
        self.assertEqual(len(passes), 2)

    def test_s2_passes_remain_bounded_when_some_ids_never_resolve(self):
        calls = []

        def run_pass(pass_number):
            calls.append(pass_number)
            return {"papers_updated": 0, "papers_unresolved": 3}

        passes = run_s2_passes(run_pass, max_passes=3)

        self.assertEqual(calls, [1, 2, 3])
        self.assertEqual(len(passes), 3)

    def test_benchmark_report_includes_all_s2_passes_and_reference_totals(self):
        pass_results = iter(
            [
                {"papers_updated": 2, "references_updated": 7, "papers_unresolved": 1},
                {"papers_updated": 1, "references_updated": 4, "papers_unresolved": 0},
            ]
        )

        def fake_command(
            command,
            _log_file,
            _resource_file,
            _phase,
            _args,
            _paths,
            _samples,
        ):
            if "--summary-file" not in command:
                return 0
            summary_path = Path(command[command.index("--summary-file") + 1])
            summary_path.write_text(json.dumps(next(pass_results)))
            return 0

        with tempfile.TemporaryDirectory() as temp_dir:
            report_dir = Path(temp_dir) / "reports"
            with patch.object(benchmark, "_run_process", side_effect=fake_command):
                with redirect_stdout(io.StringIO()):
                    exit_code = benchmark.main(
                        [
                            "--skip-crawler",
                            "--report-dir",
                            str(report_dir),
                            "--measure-path",
                            str(Path(temp_dir) / "data"),
                            "--s2-max-passes",
                            "4",
                        ]
                    )

            report_path = next(report_dir.glob("*.json"))
            report = json.loads(report_path.read_text(encoding="utf-8"))
            resource_samples_exist = Path(
                report["resource_samples_file"]
            ).is_file()

        self.assertEqual(exit_code, 0)
        self.assertEqual(len(report["s2_passes"]), 2)
        self.assertEqual(report["s2_papers_updated_total"], 3)
        self.assertEqual(report["s2_references_updated_total"], 11)
        self.assertEqual(report["s2_unresolved_after_final_pass"], 0)
        self.assertTrue(report["s2_complete"])
        self.assertNotIn("cpu", report["resource_usage"])
        self.assertNotIn("memory", report["resource_usage"])
        self.assertTrue(resource_samples_exist)


if __name__ == "__main__":
    unittest.main()
