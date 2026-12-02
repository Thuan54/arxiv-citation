import gzip
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import time
import types
import unittest
from types import SimpleNamespace
from contextlib import redirect_stdout
from unittest.mock import patch

dotenv = types.ModuleType("dotenv")
dotenv.load_dotenv = lambda: None
sys.modules.setdefault("dotenv", dotenv)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import benchmark
from analyze_crawl import analyze_crawl
from extractor import extract_source


class CrawlMetricsTest(unittest.TestCase):
    def test_analysis_uses_explicit_denominators_and_source_sizes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ids_file = root / "ids.txt"
            ids_file.write_text("2401.00001\n2401.00002\n", encoding="utf-8")
            papers_file = root / "papers.jsonl"
            papers = [
                {
                    "arxiv_id": "2401.00001",
                    "versions": [{
                        "metadata_status": "success",
                        "source_status": "success",
                        "source_size_before_filter_bytes": 100,
                        "source_size_after_filter_bytes": 60,
                    }],
                },
                {
                    "arxiv_id": "2401.00002",
                    "versions": [{
                        "metadata_status": "failed",
                        "source_status": "success",
                        "source_size_before_filter_bytes": 200,
                        "source_size_after_filter_bytes": 150,
                    }],
                },
            ]
            papers_file.write_text(
                "".join(json.dumps(row) + "\n" for row in papers),
                encoding="utf-8",
            )
            s2_file = root / "s2.jsonl"
            s2_file.write_text(
                json.dumps({
                    "arxiv_id": "2401.00001",
                    "s2_references": [{"title": "ref"}, {"title": "ref2"}],
                }) + "\n",
                encoding="utf-8",
            )

            result = analyze_crawl(ids_file, papers_file, s2_file)

        self.assertEqual(result["fully_successful_papers"], 1)
        self.assertEqual(result["overall_success_rate"], 0.5)
        self.assertEqual(
            result["source_size"]["average_before_source_filter_bytes"],
            150,
        )
        self.assertEqual(
            result["source_size"]["average_after_source_filter_bytes"],
            105,
        )
        self.assertEqual(
            result["references"]["average_references_per_crawled_paper"],
            1.0,
        )
        self.assertEqual(result["references"]["s2_metadata_success_rate"], 0.5)

    def test_extraction_keeps_source_files_and_records_filtered_sizes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive_path = root / "source.tar.gz"
            staging = root / "staging"
            staging.mkdir()
            with tarfile.open(archive_path, "w:gz") as archive:
                for name, content in (
                    ("paper.tex", b"latex"),
                    ("figure.png", b"image-data"),
                ):
                    info = tarfile.TarInfo(name)
                    info.size = len(content)
                    archive.addfile(info, io.BytesIO(content))

            removed, before, after = extract_source(archive_path, staging)
            retained_files = [path.name for path in staging.iterdir()]

        self.assertEqual(removed, 1)
        self.assertEqual(before, len(b"latex") + len(b"image-data"))
        self.assertEqual(after, len(b"latex"))
        self.assertEqual(retained_files, ["paper.tex"])

    def test_pdf_only_source_leaves_an_empty_source_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive_path = root / "paper.gz"
            staging = root / "staging"
            staging.mkdir()
            content = b"%PDF-1.7 placeholder"
            with gzip.open(archive_path, "wb") as target:
                target.write(content)

            skipped, before, after = extract_source(archive_path, staging)
            retained_files = list(staging.iterdir())

        self.assertEqual(skipped, 1)
        self.assertEqual(before, len(content))
        self.assertEqual(after, 0)
        self.assertEqual(retained_files, [])

    def test_benchmark_writes_raw_process_samples_incrementally(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output = root / "process.log"
            sample_stream = io.StringIO()
            started = time.perf_counter()
            with output.open("wb") as log_file:
                exit_code = benchmark._run_process(
                    [
                        sys.executable,
                        "-c",
                        "import time; time.sleep(0.12)",
                    ],
                    log_file,
                    sample_stream,
                    "crawler",
                    SimpleNamespace(
                        sample_interval=0.02,
                        disk_sample_interval=99,
                    ),
                    [root],
                    {
                        "started": started,
                        "disk": [],
                        "last_disk_sample": started,
                    },
                )
            samples = [
                json.loads(line)
                for line in sample_stream.getvalue().splitlines()
            ]

        self.assertEqual(exit_code, 0)
        self.assertGreaterEqual(len(samples), 2)
        self.assertTrue(all(row["phase"] == "crawler" for row in samples))
        self.assertTrue(any(row["process_tree_rss_bytes"] for row in samples))
        self.assertIn("process_tree_cpu_ticks", samples[0])

    def test_benchmark_runs_bounded_s2_passes_and_writes_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            report_dir = root / "reports"

            def fake_run(command, _log, _raw, phase, *_args):
                if phase.startswith("s2_pass"):
                    summary_path = Path(
                        command[command.index("--summary-file") + 1]
                    )
                    summary_path.write_text(json.dumps({
                        "papers_updated": 1,
                        "references_updated": 2,
                        "papers_unresolved": 0,
                    }))
                return 0

            with (
                patch.object(benchmark, "_run_process", side_effect=fake_run),
                patch.object(benchmark, "analyze_crawl", return_value={}),
                redirect_stdout(io.StringIO()),
            ):
                code = benchmark.main([
                    "--report-dir", str(report_dir),
                    "--measure-path", str(root / "data"),
                    "--s2-max-passes", "4",
                ])

            sample_path = next(report_dir.glob("*.resources.jsonl"))
            report_path = report_dir / (
                sample_path.name.removesuffix(".resources.jsonl") + ".json"
            )
            report = json.loads(report_path.read_text())
            sample_file_exists = Path(
                report["resource_samples_file"]
            ).is_file()

        self.assertEqual(code, 0)
        self.assertEqual(len(report["s2_passes"]), 1)
        self.assertEqual(report["s2_passes"][0]["papers_unresolved"], 0)
        self.assertTrue(sample_file_exists)


if __name__ == "__main__":
    unittest.main()
