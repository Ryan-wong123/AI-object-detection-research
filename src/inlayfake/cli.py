"""Command-line entry point: ``python -m inlayfake <stage> --config configs/x.yaml``."""

from __future__ import annotations

import argparse
import importlib
import json

from inlayfake.config import load_config

# Stage name -> one-line description (ARCHITECTURE.md §3). Implemented stages live in
# inlayfake.stages.<name> and expose run(cfg, **kwargs) -> dict.
STAGES = {
    "sample": "select COCO val2017 sources and assign splits",
    "plan": "choose target category and insertion boxes (shared by C2-C5)",
    "generate": "produce C0-C5 images with the encoding policy",
    "preview": "write an HTML contact sheet of generated conditions",
    "audit": "flag candidate missing labels on C0 for manual review",
    "verify": "verify insertions (OWLv2), SAM masks, actual-change masks, write ledger",
    "insert": "generate + verify in rounds until every edit passed or ran out of attempts",
    "detect": "run the four detector families",
    "forensics": "run hand-crafted and learned forensic methods",
    "cropcls": "L3 crop classifier: CLIP features + logistic regression (CPU)",
    "compose": "CLIP features of crops at predicted boxes (composed origin systems, CPU/GPU)",
    "postproc": "derive robustness variants (JPEG, resize, blur, screenshot) of the test images",
    "openimages": "Open Images held-out domain: build the COCO-format subset (--download: fetch)",
    "evaluate": "compute metrics with grouped bootstrap CIs",
    "report": "per-image table of the photos used and what each detector found",
    "viewer": "web page comparing COCO labels with every detector's boxes",
    "spots": "web page to accept or reject planned natural spots before generation",
    "editaudit": "clickable human audit of the AI edits, saved into audit_edits.csv",
    "vlm": "Stage 2: VLM origin claims (plain / grounded prompts)",
}
IMPLEMENTED = {
    "sample",
    "plan",
    "generate",
    "preview",
    "detect",
    "forensics",
    "audit",
    "evaluate",
    "report",
    "viewer",
    "verify",
    "insert",
    "spots",
    "editaudit",
    "vlm",
    "cropcls",
    "compose",
    "postproc",
    "openimages",
}


def full_speed_in_background() -> None:
    """Opt this process out of Windows power throttling (EcoQoS).

    Windows 11 slows down processes it treats as background work: `evaluate` started without a
    window (scripts/run_stages.py detached) ran each AP resample in ~2.8 s instead of ~0.5 s
    (2026-10-23). The opt-out is per process (SetProcessInformation), not a system setting.
    """
    import sys

    if sys.platform != "win32":
        return
    import ctypes

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [
            ("Version", ctypes.c_ulong),
            ("ControlMask", ctypes.c_ulong),
            ("StateMask", ctypes.c_ulong),
        ]

    execution_speed = 0x1  # PROCESS_POWER_THROTTLING_EXECUTION_SPEED; StateMask 0 = never throttle
    state = PowerThrottlingState(1, execution_speed, 0)
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p  # a 64-bit pseudo-handle, not an int
    kernel32.SetProcessInformation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_ulong,
    ]
    ok = kernel32.SetProcessInformation(
        kernel32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)
    )  # 4 = ProcessPowerThrottling
    if not ok:
        print("[inlayfake] could not opt out of Windows power throttling", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="inlayfake", description=__doc__)
    sub = parser.add_subparsers(dest="stage", metavar="stage")
    for name, desc in STAGES.items():
        p = sub.add_parser(name, help=desc + ("" if name in IMPLEMENTED else " [not yet]"))
        p.add_argument("--config", default="configs/default.yaml")
        if name in ("generate", "preview", "insert"):
            p.add_argument("--limit", type=int, default=None, help="only the first N sources")
        if name == "preview":
            p.add_argument(
                "--all-attempts",
                action="store_true",
                help="also show rejected and unchecked attempts (default: benchmark images only)",
            )
        if name == "viewer":
            p.add_argument(
                "--share",
                action="store_true",
                help="self-contained copy in docs/results/<week folder>/ to commit or share",
            )
        if name == "audit":
            p.add_argument(
                "--review",
                action="store_true",
                help="only build <work>/audit_review.html from the current decisions",
            )
            p.add_argument(
                "--share",
                action="store_true",
                help="with --review: write the page into the week's website folder (docs/results/)",
            )
        if name == "openimages":
            p.add_argument(
                "--download",
                action="store_true",
                help="fetch the annotation files, the chosen photos and their masks (network)",
            )
        if name in ("spots", "editaudit"):
            p.add_argument(
                "--serve", action="store_true", help="also serve it and save every click"
            )
            p.add_argument("--port", type=int, default=None, help="spots: 8767, editaudit: 8769")
        if name == "preview":
            p.add_argument(
                "--share",
                action="store_true",
                help="self-contained copy of all photos in docs/results/<week folder>/ to share",
            )
    args = parser.parse_args(argv)
    if args.stage is None:
        parser.print_help()
        return 0
    if args.stage not in IMPLEMENTED:
        raise SystemExit(f"stage {args.stage!r} is not implemented yet (see ARCHITECTURE.md)")
    cfg = load_config(args.config)
    full_speed_in_background()
    module = importlib.import_module(f"inlayfake.stages.{args.stage}")
    kwargs = {"limit": args.limit} if getattr(args, "limit", None) is not None else {}
    if getattr(args, "share", False):
        kwargs["share"] = True
    if getattr(args, "download", False):
        kwargs["download_files"] = True
    if getattr(args, "review", False):
        kwargs["review"] = True
    if getattr(args, "serve", False):
        kwargs["serve_page"] = True
    if args.stage in ("spots", "editaudit") and args.port is not None:
        kwargs["port"] = args.port
    if getattr(args, "all_attempts", False):
        kwargs["all_attempts"] = True
    result = module.run(cfg, **kwargs)
    print(json.dumps(result, indent=2))
    return 0
