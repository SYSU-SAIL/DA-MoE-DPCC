"""Convert KITTI Odometry Velodyne scans to reference and R1–R6 geometry PLYs."""

import argparse
from pathlib import Path

import numpy as np
import yaml

from utils.ply import write_xyz


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "kitti.yaml"
OFFSET = 1 << 17
MILLIMETER = np.float32(0.001)


def read_scan(path):
    size = path.stat().st_size
    if not size or size % 16:
        raise ValueError(f"Expected 16 bytes per KITTI XYZ/intensity record in {path}")
    points = np.fromfile(path, dtype="<f4").reshape(-1, 4)[:, :3]
    if not np.isfinite(points).all():
        raise ValueError(f"Non-finite XYZ coordinate in {path}")
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="KITTI Odometry sequences directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for prepared PLYs")
    parser.add_argument("--sequences", nargs="+", help="Override the default sequences 11–21")
    parser.add_argument("--rates", nargs="+", help="Prepare only the selected rate points")
    parser.add_argument("--frames", type=int, default=300, help="Leading frames per sequence (default: 300)")
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    sequences = list(dict.fromkeys(args.sequences or config["sequences"]))
    rates = list(dict.fromkeys(args.rates or config["rates"]))
    if any(len(seq) != 2 or not seq.isascii() or not seq.isdecimal() or int(seq) > 21 for seq in sequences):
        parser.error("Sequences must be two-digit KITTI IDs from 00 to 21")
    if unknown := set(rates) - config["rates"].keys():
        parser.error(f"Unknown rate points: {', '.join(sorted(unknown))}")
    if args.frames < 2:
        parser.error("--frames must be at least 2")

    scans = {}
    for sequence in sequences:
        velodyne = args.input.expanduser() / sequence / "velodyne"
        scans[sequence] = sorted(velodyne.glob("*.bin"))[:args.frames]
        if len(scans[sequence]) < 2:
            parser.error(f"Expected at least two .bin frames in {velodyne}")

    root = args.output.expanduser()
    root.mkdir(parents=True, exist_ok=False)
    for sequence, frames in scans.items():
        ref_dir = root / "reference" / sequence
        ref_dir.mkdir(parents=True)
        rate_dirs = {rate: root / rate / sequence for rate in rates}
        for rate_dir in rate_dirs.values():
            rate_dir.mkdir(parents=True)

        clipped = 0
        for scan in frames:
            # Replicate the original KITTI conversion at half-millimeter boundaries.
            points_mm = np.rint(read_scan(scan) / MILLIMETER)
            clipped += np.count_nonzero((points_mm < -OFFSET) | (points_mm >= OFFSET))
            reference = np.clip(points_mm + OFFSET, 0, 2 * OFFSET - 1)
            name = scan.with_suffix(".ply").name
            write_xyz(ref_dir / name, reference)
            for rate, rate_dir in rate_dirs.items():
                settings = config["rates"][rate]
                quantized = np.rint(reference / settings["quan_step"]).astype(np.int32)
                np.minimum(quantized, settings["max_bound"] - 1, out=quantized)
                write_xyz(rate_dir / name, np.unique(quantized, axis=0))
        print(f"{sequence}: {len(frames)} frames, {clipped} coordinates clipped to the 18-bit range", flush=True)


if __name__ == "__main__":
    main()
