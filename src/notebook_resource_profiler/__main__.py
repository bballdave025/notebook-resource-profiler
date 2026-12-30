"""Print a profiler capability report. All diagnostics are local."""

import argparse
import json

from .profiler import ResourceProfiler, _format_report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--dry-run", action="store_true", help="Read package metadata only (default)."
    )
    modes.add_argument(
        "--check",
        action="store_true",
        help="Check CPU libraries, Torch and device availability.",
    )
    modes.add_argument(
        "--smoke",
        action="store_true",
        help="Also test a 2x2 Torch product on the selected device.",
    )
    parser.add_argument("--device", default="cpu", help="cpu (default), auto, cuda, cuda:N")
    parser.add_argument("--level", default=1, type=int, choices=(0, 1, 2))
    parser.add_argument("--flops", choices=("none", "torch", "counted_float"), default="none")
    parser.add_argument(
        "--hourly-rate-usd", type=float, help="Optional illustrative rate for level 2."
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Explain optional installations and limitations.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit the full machine-readable report."
    )
    args = parser.parse_args(argv)
    try:
        config = ResourceProfiler(
            level=args.level,
            device=args.device,
            flop_backend=args.flops,
            hourly_rate_usd=args.hourly_rate_usd,
        )
    except ValueError as exc:
        parser.error(str(exc))
    dry = not (args.smoke or args.check)
    report = config.diagnose(dry_run=dry, smoke=args.smoke, display=False)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(_format_report(report, args.verbose))
    runtime = report["runtime"]
    if not dry and not runtime.get("selected"):
        return 1
    if args.smoke and (not runtime["smoke"] or not all(runtime["smoke"].values())):
        return 1
    if not dry and config._backend() != "none":
        key = "Torch FLOP API" if config._backend() == "torch" else "scalar API"
        if not runtime.get(key):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
