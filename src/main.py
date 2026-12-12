"""TrackVision entry point (Desktop GUI default, optional CLI mode)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import PipelineConfig, enforce_offline_env
from src.pipeline.runner import JobProgress, run_full_job


def _run_cli(args: argparse.Namespace) -> int:
    cfg = PipelineConfig(
        recursive=not args.no_recursive,
        device=args.device,
        expected_bike_count=args.expected_bikes,
        detection_batch_size=args.det_batch_size,
        embedding_batch_size=args.emb_batch_size,
        ocr_enabled=not args.no_ocr,
        copy_mode=args.copy_mode,
        generate_contact_sheets=not args.no_contact_sheets,
    )

    def _on_prog(p: JobProgress) -> None:
        print(
            f"[{p.stage_index}/{p.total_stages} {p.stage}] "
            f"{p.completed}/{p.total} ({p.items_per_second:.2f}/s) - {p.message}",
            flush=True,
        )

    result = run_full_job(
        input_dir=args.input,
        output_dir=args.output,
        config=cfg,
        progress_callback=_on_prog,
    )
    print("\nJob Summary:")
    print(json.dumps(result, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    enforce_offline_env()
    parser = argparse.ArgumentParser(
        description="TrackVision — Offline Race Bike Identification & Grouping"
    )
    parser.add_argument("--cli", action="store_true", help="Run headlessly via CLI instead of GUI")
    parser.add_argument("--open-job", help="Open an existing job folder directly in the GUI")
    parser.add_argument("--input", help="Input photos folder (CLI mode)")
    parser.add_argument("--output", help="Output job folder (CLI mode)")
    parser.add_argument("--expected-bikes", type=int, default=None, help="Optional bike count hint")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--copy-mode", choices=["copy", "hardlink"], default="copy")
    parser.add_argument("--det-batch-size", type=int, default=4)
    parser.add_argument("--emb-batch-size", type=int, default=16)
    parser.add_argument("--no-recursive", action="store_true")
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--no-contact-sheets", action="store_true")

    args = parser.parse_args(argv)
    if args.cli:
        if not args.input or not args.output:
            parser.error("--cli requires both --input and --output")
        return _run_cli(args)

    from src.gui.app import launch_gui

    return launch_gui(initial_job_dir=Path(args.open_job) if args.open_job else None)


if __name__ == "__main__":
    sys.exit(main())
