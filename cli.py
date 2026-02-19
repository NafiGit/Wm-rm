#!/usr/bin/env python3
"""CLI for the watermark remover."""

import argparse
import sys
from pathlib import Path

from watermark_remover import (
    remove_watermark_auto,
    remove_watermark_color,
    remove_watermark_frequency,
    remove_watermark_inpaint,
)


def _default_output(input_path: str, suffix: str = "_clean") -> str:
    p = Path(input_path)
    return str(p.with_stem(p.stem + suffix))


def cmd_inpaint(args: argparse.Namespace) -> None:
    region = None
    if args.region:
        parts = [int(v) for v in args.region.split(",")]
        if len(parts) != 4:
            sys.exit("--region must be x,y,w,h (four comma-separated integers)")
        region = tuple(parts)

    out = args.output or _default_output(args.image)
    remove_watermark_inpaint(
        args.image,
        out,
        region=region,
        mask_path=args.mask,
        inpaint_radius=args.radius,
        method=args.method,
    )
    print(f"Saved: {out}")


def cmd_auto(args: argparse.Namespace) -> None:
    out = args.output or _default_output(args.image)
    remove_watermark_auto(
        args.image,
        out,
        light_thresh=args.threshold,
        min_area=args.min_area,
        dilate_iter=args.dilate,
        inpaint_radius=args.radius,
    )
    print(f"Saved: {out}")


def cmd_frequency(args: argparse.Namespace) -> None:
    out = args.output or _default_output(args.image)
    remove_watermark_frequency(
        args.image,
        out,
        notch_radius=args.notch_radius,
        peak_threshold=args.peak_threshold,
    )
    print(f"Saved: {out}")


def cmd_color(args: argparse.Namespace) -> None:
    def parse_hsv(s: str) -> tuple[int, int, int]:
        parts = [int(v) for v in s.split(",")]
        if len(parts) != 3:
            sys.exit("HSV values must be three comma-separated integers (h,s,v)")
        return (parts[0], parts[1], parts[2])

    lower = parse_hsv(args.lower) if args.lower else (0, 0, 200)
    upper = parse_hsv(args.upper) if args.upper else (180, 50, 255)

    out = args.output or _default_output(args.image)
    remove_watermark_color(
        args.image,
        out,
        lower_color=lower,
        upper_color=upper,
        dilate_iter=args.dilate,
        inpaint_radius=args.radius,
    )
    print(f"Saved: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="watermark-remover",
        description="Remove watermarks from images using various techniques.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- inpaint ---------------------------------------------------------
    p_inp = sub.add_parser(
        "inpaint",
        help="Remove watermark by inpainting a region or mask.",
    )
    p_inp.add_argument("image", help="Path to the watermarked image.")
    p_inp.add_argument("-o", "--output", help="Output path (default: <name>_clean.<ext>).")
    p_inp.add_argument(
        "-r", "--region",
        help="Watermark bounding box as x,y,w,h (pixels).",
    )
    p_inp.add_argument(
        "-m", "--mask",
        help="Path to a grayscale mask image (white = watermark).",
    )
    p_inp.add_argument("--radius", type=int, default=7, help="Inpaint radius (default: 7).")
    p_inp.add_argument(
        "--method", choices=["telea", "ns"], default="telea",
        help="Inpainting algorithm (default: telea).",
    )
    p_inp.set_defaults(func=cmd_inpaint)

    # --- auto ------------------------------------------------------------
    p_auto = sub.add_parser(
        "auto",
        help="Auto-detect and remove light / semi-transparent watermarks.",
    )
    p_auto.add_argument("image", help="Path to the watermarked image.")
    p_auto.add_argument("-o", "--output", help="Output path.")
    p_auto.add_argument(
        "-t", "--threshold", type=int, default=200,
        help="Brightness threshold for detection (0-255, default: 200).",
    )
    p_auto.add_argument("--min-area", type=int, default=500, help="Min contour area (default: 500).")
    p_auto.add_argument("--dilate", type=int, default=5, help="Dilation iterations (default: 5).")
    p_auto.add_argument("--radius", type=int, default=7, help="Inpaint radius (default: 7).")
    p_auto.set_defaults(func=cmd_auto)

    # --- frequency -------------------------------------------------------
    p_freq = sub.add_parser(
        "frequency",
        help="Remove repeating/tiled watermarks via frequency filtering.",
    )
    p_freq.add_argument("image", help="Path to the watermarked image.")
    p_freq.add_argument("-o", "--output", help="Output path.")
    p_freq.add_argument("--notch-radius", type=int, default=10, help="Notch filter radius (default: 10).")
    p_freq.add_argument(
        "--peak-threshold", type=float, default=0.8,
        help="Normalized magnitude threshold for peak detection (default: 0.8).",
    )
    p_freq.set_defaults(func=cmd_frequency)

    # --- color -----------------------------------------------------------
    p_clr = sub.add_parser(
        "color",
        help="Remove watermark by targeting a specific HSV colour range.",
    )
    p_clr.add_argument("image", help="Path to the watermarked image.")
    p_clr.add_argument("-o", "--output", help="Output path.")
    p_clr.add_argument("--lower", help="Lower HSV bound as h,s,v (default: 0,0,200).")
    p_clr.add_argument("--upper", help="Upper HSV bound as h,s,v (default: 180,50,255).")
    p_clr.add_argument("--dilate", type=int, default=3, help="Dilation iterations (default: 3).")
    p_clr.add_argument("--radius", type=int, default=7, help="Inpaint radius (default: 7).")
    p_clr.set_defaults(func=cmd_color)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
