import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def write_metric_ply(path, cloud):
    if not o3d.io.write_point_cloud(str(path), cloud, write_ascii=True):
        raise OSError(f"Could not write {path}")
    # pc_error requires float properties. Match the original ASCII export.
    contents = path.read_bytes()
    header, payload = contents.split(b"end_header\n", 1)
    path.write_bytes(header.replace(b"property double ", b"property float ") + b"end_header\n" + payload)


class Distortion:
    def __init__(self, pc_error):
        self.pc_error = pc_error.resolve()
        if not self.pc_error.is_file() or not os.access(self.pc_error, os.X_OK):
            raise ValueError(f"pc_error is missing or not executable: {self.pc_error}")

    def measure(self, reference, reconstruction, step):
        ref = o3d.io.read_point_cloud(str(reference))
        rec = o3d.io.read_point_cloud(str(reconstruction))
        if ref.is_empty() or rec.is_empty():
            raise ValueError(f"Could not read geometry from {reference} or {reconstruction}")
        points_a = np.asarray(ref.points)
        points_b = np.asarray(rec.points) * step
        rec = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points_b))
        ref.estimate_normals()

        with TemporaryDirectory(prefix="dmetric-") as directory:
            original = Path(directory) / "reference.ply"
            reconstructed = Path(directory) / "reconstructed.ply"
            write_metric_ply(original, ref)
            write_metric_ply(reconstructed, rec)
            process = subprocess.run([str(self.pc_error), "-a", str(original), "-b", str(reconstructed),
                                      "-n", str(original), "--hausdorff=1", "--resolution=30000", "--nbThreads=1"],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if process.returncode:
                raise RuntimeError(f"pc_error failed for {reference}:\n{process.stdout}")

        scores = dict(line.split(":", 1) for line in process.stdout.splitlines() if ":" in line)
        scores = {name.strip(): value.strip() for name, value in scores.items()}
        d1 = float(scores["mseF,PSNR (p2point)"])
        d2 = float(scores["mseF,PSNR (p2plane)"])
        ab = cKDTree(points_b).query(points_a, k=1)[0]
        ba = cKDTree(points_a).query(points_b, k=1)[0]
        return d1, d2, float(np.mean(ab ** 2) + np.mean(ba ** 2))
