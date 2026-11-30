def write_xyz(path, points):
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
    header += [f"property float {field}" for field in "xyz"]
    with path.open("wb") as output:
        output.write(("\n".join([*header, "end_header"]) + "\n").encode("ascii"))
        points.astype("<f4", copy=False).tofile(output)


def vertex_count(path):
    with path.open("rb") as ply:
        if ply.readline().strip() == b"ply":
            for line in ply:
                fields = line.split()
                if fields[:2] == [b"element", b"vertex"] and len(fields) == 3:
                    count = int(fields[2])
                    if count > 0:
                        return count
                    break
                if fields == [b"end_header"]:
                    break
    raise ValueError(f"No positive PLY vertex count in {path}")
