#!/usr/bin/env python3
"""Audit the indexed topology of exported RE10K and stress-test triangle meshes.

Run `.venv/bin/python scripts/repro/audit_mesh.py` after inference. The output
is keyed by scene or scene-variant in outputs/stress/audit.json. Unprefixed
counts refer to the post-processed PLY and raw_* to the preceding PLY.
Adjacency is by vertex index, without welding nearby or overlapping triangles.
"""

from __future__ import annotations

import argparse
import filecmp
import json
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[2]
RAW = "DIRECT_triangle_mesh"
POST = RAW + "_post.ply"


def topology(n_vertices: int, faces: np.ndarray) -> dict:
    if not len(faces) or faces.shape[1:] != (3,):
        raise ValueError("Expected a non-empty triangle mesh")
    if faces.min() < 0 or faces.max() >= n_vertices:
        raise ValueError("A face references an invalid vertex index")
    if np.any(faces == np.roll(faces, -1, axis=1)):
        raise ValueError("Degenerate face contains repeated vertex indices")

    refs = np.bincount(faces.ravel(), minlength=n_vertices)
    shared = int(np.count_nonzero(refs > 1))
    if not shared:
        # If every vertex belongs to at most one triangle, every edge is exposed.
        boundary, two_sided, nonmanifold = 3 * len(faces), 0, 0
    else:
        # Encode undirected pairs as integers to avoid a large Python edge map.
        end = np.roll(faces, -1, axis=1)
        edge_ids = np.minimum(faces, end).astype(np.int64) * n_vertices + np.maximum(faces, end)
        _, uses = np.unique(edge_ids, return_counts=True)
        boundary = int(np.count_nonzero(uses == 1))
        two_sided = int(np.count_nonzero(uses == 2))
        nonmanifold = int(np.count_nonzero(uses > 2))

    edges = boundary + two_sided + nonmanifold
    closed = not boundary and not nonmanifold
    if nonmanifold:
        kind = "nonmanifold"
    elif not shared:
        kind = "independent_triangles"
    else:
        kind = "edge_closed" if closed else "open"

    return {
        "vertices": n_vertices,
        "faces": len(faces),
        "unreferenced_vertices": int(np.count_nonzero(refs == 0)),
        "single_use_vertices": int(np.count_nonzero(refs == 1)),
        "shared_vertices": shared,
        "max_vertex_refs": int(refs.max()),
        "edges": edges,
        "boundary_edges": boundary,
        "shared_edges": two_sided,
        "nonmanifold_edges": nonmanifold,
        "boundary_ratio": boundary / edges,
        "edge_closed": closed,
        # Closed edges alone cannot certify water tightness without additional
        # vertex-manifold and self-intersection tests.
        "watertight": None if closed else False,
        "topology": kind,
    }


def read_stats(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def measure(path: Path) -> dict:
    mesh = o3d.io.read_triangle_mesh(str(path), enable_post_processing=False)
    return {**topology(len(mesh.vertices), np.asarray(mesh.triangles)), "bytes": path.stat().st_size}


def audit(path: Path) -> dict:
    row = measure(path)
    raw = path.with_name(RAW + ".ply")
    trim = read_stats(path.with_name(RAW + "_trim_stats.json"))
    post = read_stats(path.with_name(RAW + "_post_stats.json"))
    if raw.is_file():
        original = measure(raw)
    else:
        original = dict.fromkeys(row)
        original.update(vertices=post.get("input_vertices"), faces=post.get("input_triangles"))
    raw_faces = original["faces"]
    for key, value in (("input_vertices", original["vertices"]), ("input_triangles", raw_faces),
                       ("output_vertices", row["vertices"]), ("output_triangles", row["faces"])):
        if key in post and post[key] != value:
            raise ValueError(f"{path}: {key} mismatch ({post[key]} in stats vs {value} in PLY)")
    return {
        **row,
        **{f"raw_{name}": value for name, value in original.items()},
        "candidate_faces": trim.get("triangles_before_opacity"),
        "opacity_faces": trim.get("triangles_after_opacity"),
        "removed_faces": raw_faces - row["faces"] if raw_faces is not None else None,
    }


def discover(outputs: Path) -> dict[str, Path]:
    files = {path.parents[1].name: path for path in sorted((outputs / "custom_mesh").glob(f"*/mesh/{POST}"))}
    for path in sorted((outputs / "stress").glob(f"*/model/mesh/{POST}")):
        run = path.parents[2]
        key = run.name
        # Extrapolation and verification runs can reuse a baseline verbatim.
        scene = read_stats(run / "input/metadata.json").get("scene", key.removesuffix("-extrapolate"))
        base = files.get(scene)
        if base and filecmp.cmp(base, path, shallow=False):
            continue
        if key in files:
            raise ValueError(f"Duplicate mesh key: {key}")
        files[key] = path
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    files = discover(args.outputs)
    if not files:
        parser.error(f"No {POST} meshes under {args.outputs}")
    rows = {}
    for key, path in files.items():
        row = rows[key] = audit(path)
        print(f"{key}: {row['faces']:,} faces, {row['shared_vertices']:,} shared vertices, "
              f"{row['boundary_edges']:,}/{row['edges']:,} boundary edges, {row['topology']}")
    dest = args.outputs / "stress/audit.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(dest)
    print(f"Wrote {len(rows)} meshes to {dest}")


if __name__ == "__main__":
    main()
