"""Command-line interface for Cortex-bren."""

from __future__ import annotations

import argparse
import sys

from cortex import __version__


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="cortex",
        description="Cortex-bren: High-performance AI inference optimization platform",
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # serve command
    serve_parser = subparsers.add_parser("serve", help="Start inference server")
    serve_parser.add_argument("--model", required=True, help="Path to model file")
    serve_parser.add_argument("--host", default="0.0.0.0", help="Server host")
    serve_parser.add_argument("--port", type=int, default=8000, help="Server port")
    serve_parser.add_argument("--workers", type=int, default=1, help="Number of workers")
    serve_parser.add_argument("--device", default="cuda:0", help="Target device")
    serve_parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "int8"])

    # benchmark command
    bench_parser = subparsers.add_parser("benchmark", help="Run benchmarks")
    bench_parser.add_argument("--model", help="Path to model file")
    bench_parser.add_argument("--iterations", type=int, default=100)

    # info command
    info_parser = subparsers.add_parser("info", help="Show system info")

    args = parser.parse_args()

    if args.command == "serve":
        _serve(args)
    elif args.command == "benchmark":
        _benchmark(args)
    elif args.command == "info":
        _info()
    else:
        parser.print_help()


def _serve(args):
    """Start the inference server."""
    import uvicorn
    from cortex.api.server import create_app
    from cortex.core.config import CortexConfig, ModelConfig

    config = CortexConfig(
        model=ModelConfig(
            path=args.model,
            device=args.device,
            precision=args.precision,
        ),
    )

    app = create_app(config)
    uvicorn.run(app, host=args.host, port=args.port, workers=args.workers)


def _benchmark(args):
    """Run benchmarks."""
    from examples.benchmark import main as run_benchmark
    run_benchmark()


def _info():
    """Show system information."""
    import platform

    print("Cortex-bren System Information")
    print("=" * 40)
    print(f"Version: {__version__}")
    print(f"Python: {platform.python_version()}")
    print(f"Platform: {platform.platform()}")

    # Check for GPU
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            print(f"\nGPU(s):")
            for line in result.stdout.strip().split("\n"):
                print(f"  {line}")
        else:
            print("\nGPU: None detected")
    except FileNotFoundError:
        print("\nGPU: nvidia-smi not found")


if __name__ == "__main__":
    main()
