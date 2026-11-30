"""Encode KITTI sequences and report bits per original point."""

import argparse
import csv
import os
import random
from pathlib import Path
from statistics import mean

import yaml


CONFIG = Path(__file__).resolve().parent / "configs" / "kitti.yaml"
FRAME_COLUMNS = ["frame", "points", "bg_bytes", "en_bytes", "bpp"]
SUMMARY_COLUMNS = ["rate", "sequence", "frames", "points", "compressed_bytes", "bpp",
                   "mean_frame_bpp", "reference_bytes", "bpp_with_reference"]
DISTORTION_COLUMNS = ["d1_psnr", "d2_psnr", "chamfer_distance"]


def match_frames(reference, quantized):
    def ply_files(root):
        return sorted(path.relative_to(root).as_posix() for path in root.rglob("*.ply") if path.is_file())

    frames = ply_files(reference)
    if len(frames) < 2 or frames != ply_files(quantized):
        raise ValueError(f"Expected at least two matching PLY frames in {reference} and {quantized}")
    return frames


def stream_size(path):
    size = path.stat().st_size
    if not size:
        raise ValueError(f"Empty bitstream: {path}")
    return size


def evaluate_sequence(rate, sequence, data_root, output, frames, encoder, decoder, distortion, step):
    from utils.ply import vertex_count

    reference = data_root / "reference" / sequence
    quantized = data_root / rate / sequence
    counts = [vertex_count(reference / frame) for frame in frames]
    for frame in frames:
        vertex_count(quantized / frame)

    run = output / rate / sequence
    streams = run / "bitstream"
    streams.mkdir(parents=True)
    encoder.encode_pcc_dir(str(quantized), str(streams))
    reference_size = stream_size(streams / "000000.bg")

    decoded = run / "decoded"
    if decoder:
        decoder.decode_pcc_dir(str(streams), str(decoded))
        for index in range(len(frames)):
            vertex_count(decoded / f"{index:06d}.ply")

    rows = []
    for index, frame in enumerate(frames[1:], start=1):
        stem = f"{index:06d}"
        bg = stream_size(streams / f"{stem}.bg")
        en = stream_size(streams / f"{stem}.en")
        row = [frame, counts[index], bg, en, 8 * (bg + en) / counts[index]]
        if distortion:
            reconstruction = decoded / f"{stem}.ply" if decoder else quantized / frame
            row.extend(distortion.measure(reference / frame, reconstruction, step))
        rows.append(row)

    columns = FRAME_COLUMNS + (DISTORTION_COLUMNS if distortion else [])
    with (run / "frames.csv").open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(columns)
        writer.writerows(rows)

    point_count = sum(counts[1:])
    compressed = sum(row[2] + row[3] for row in rows)
    bpp = 8 * compressed / point_count
    summary = [rate, sequence, len(rows), point_count, compressed, bpp, mean(row[4] for row in rows),
               reference_size, 8 * (compressed + reference_size) / sum(counts)]
    if distortion:
        summary.extend(mean(row) for row in zip(*(row[5:] for row in rows)))
    print(f"KITTI {sequence} {rate}: {bpp:.6f} bits/point across {len(rows)} predicted frames", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--data-root", type=Path, required=True, help="Prepared reference and rate-point PLYs")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Sparse PCC4DEC checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="New directory for bitstreams and measurement CSVs")
    parser.add_argument("--sequences", nargs="+", help="Override the default sequences 11–21")
    parser.add_argument("--rates", nargs="+", help="Run only the selected rate points")
    parser.add_argument("--decode", action="store_true", help="Also reconstruct the quantized geometry")
    parser.add_argument("--pc-error", type=Path, help="Path to MPEG pc_error for optional D1/D2 PSNR and Chamfer distance")
    args = parser.parse_args()

    config_path = args.config.expanduser()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    network_path = config_path.parent / Path(config["network_cfg"]).expanduser()
    network = yaml.safe_load(network_path.read_text(encoding="utf-8"))["network"]
    sequences = list(dict.fromkeys(args.sequences or config["sequences"]))
    rates = list(dict.fromkeys(args.rates or config["rates"]))
    if any(len(seq) != 2 or not seq.isascii() or not seq.isdecimal() or int(seq) > 21 for seq in sequences):
        parser.error("Sequences must be two-digit KITTI IDs from 00 to 21")
    if unknown := set(rates) - config["rates"].keys():
        parser.error(f"Unknown rate points: {', '.join(sorted(unknown))}")
    checkpoint = args.checkpoint.expanduser()
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")
    output = args.output.expanduser()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    data_root = args.data_root.expanduser()
    frames = {(rate, seq): match_frames(data_root / "reference" / seq, data_root / rate / seq)
              for rate in rates for seq in sequences}

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False

    from utils.encoder_serial_api import EncodeSerialAPI

    if args.decode:
        from utils.decoder_api import DecoderAPI

    distortion = None
    if args.pc_error:
        from utils.distortion import Distortion

        distortion = Distortion(args.pc_error.expanduser())

    output.mkdir(parents=True, exist_ok=False)
    columns = SUMMARY_COLUMNS + (DISTORTION_COLUMNS if distortion else [])
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as summary_file:
        writer = csv.writer(summary_file)
        writer.writerow(columns)
        for rate in rates:
            settings = config["rates"][rate]
            rate_network = dict(network, **settings.get("network_cfg_update", {}))
            codec = dict(network_cfg=rate_network, check_point=str(checkpoint), batch_size=config["batch_size"],
                         level_max=settings["bit_wide"], max_bounding=settings["max_bound"],
                         pos_factor=settings["quan_step"])
            encoder = EncodeSerialAPI(**codec)
            decoder = DecoderAPI(**codec) if args.decode else None
            for sequence in sequences:
                summary = evaluate_sequence(rate, sequence, data_root, output, frames[rate, sequence],
                                            encoder, decoder, distortion, settings["quan_step"])
                writer.writerow(summary)
                summary_file.flush()
            del encoder, decoder


if __name__ == "__main__":
    main()
