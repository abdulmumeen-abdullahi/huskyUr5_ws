#!/usr/bin/env python3
"""Extract world-frame <box> AABBs from clearpath_warehouse.sdf + Fuel cache."""

import argparse
import math
from pathlib import Path
import sys
from urllib.parse import unquote
import xml.etree.ElementTree as ET

DEFAULT_WORLD = (
    Path(__file__).resolve().parents[1]
    / 'husky_ur5_gazebo'
    / 'worlds'
    / 'clearpath_warehouse.sdf'
)
FUEL_ROOTS = [
    Path.home() / '.gz' / 'fuel',
    Path.home() / '.ignition' / 'fuel',
]


def find_cached_sdf(uri: str):
    parts = [p for p in unquote(uri.strip()).split('/') if p]
    if 'models' not in parts:
        return None
    idx = parts.index('models')
    if idx < 1 or idx + 1 >= len(parts):
        return None
    owner, mname = parts[idx - 1].lower(), parts[idx + 1].lower()
    for root in FUEL_ROOTS:
        if not root.exists():
            continue
        for host in root.iterdir():
            if not host.is_dir():
                continue
            own_dir = next((d for d in host.iterdir() if d.is_dir() and d.name.lower() == owner), None)
            if not own_dir or not (own_dir / 'models').is_dir():
                continue
            mod_dir = next((d for d in (own_dir / 'models').iterdir() if d.is_dir() and d.name.lower() == mname), None)
            if not mod_dir:
                continue
            versions = sorted(
                [v for v in mod_dir.iterdir() if v.is_dir() and v.name.isdigit()],
                key=lambda v: int(v.name),
                reverse=True,
            )
            for v in versions + [mod_dir]:
                sdf = v / 'model.sdf'
                if sdf.is_file():
                    return sdf
    return None


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def parse_pose(text):
    vals = [float(v) for v in (text or '0 0 0 0 0 0').split()]
    x, y, z, r, p, yw = (vals + [0.0] * 6)[:6]
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(yw), math.sin(yw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, x],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, y],
        [-sp,     cp * sr,                cp * cr,                z],
        [0.0,     0.0,                    0.0,                    1.0],
    ]


def xform(t, pt):
    return (
        t[0][0] * pt[0] + t[0][1] * pt[1] + t[0][2] * pt[2] + t[0][3],
        t[1][0] * pt[0] + t[1][1] * pt[1] + t[1][2] * pt[2] + t[1][3],
        t[2][0] * pt[0] + t[2][1] * pt[1] + t[2][2] * pt[2] + t[2][3],
    )


def extract_boxes(world_sdf: Path):
    tree = ET.parse(world_sdf)
    results = []
    for inc in tree.iter('include'):
        name = inc.findtext('name', '').strip()
        uri = inc.findtext('uri', '').strip()
        if name in ('ground_plane', 'warehouse') or not uri:
            continue
        sdf_path = find_cached_sdf(uri)
        if sdf_path is None:
            print(f'# MISSING cache: {name} -> {uri}', file=sys.stderr)
            continue
        model = ET.parse(sdf_path).getroot().find('model')
        if model is None:
            continue
        inc_pose = inc.find('pose')
        mod_pose = model.find('pose')
        tm = parse_pose(
            inc_pose.text if inc_pose is not None
            else (mod_pose.text if mod_pose is not None else None)
        )
        for link in model.findall('link'):
            lp = link.find('pose')
            if lp is not None and lp.attrib.get('relative_to'):
                print(f'# WARN relative_to on {name}/link: {lp.attrib["relative_to"]}', file=sys.stderr)
            tl = mat_mul(tm, parse_pose(lp.text if lp is not None else None))
            for col in link.findall('collision'):
                cp_el = col.find('pose')
                if cp_el is not None and cp_el.attrib.get('relative_to'):
                    print(f'# WARN relative_to on {name}/collision: {cp_el.attrib["relative_to"]}', file=sys.stderr)
                tc = mat_mul(tl, parse_pose(cp_el.text if cp_el is not None else None))
                size_txt = col.findtext('geometry/box/size')
                if not size_txt:
                    continue
                sx, sy, sz = [float(v) / 2.0 for v in size_txt.split()]
                pts = [xform(tc, (dx, dy, dz)) for dx in (-sx, sx) for dy in (-sy, sy) for dz in (-sz, sz)]
                bb = (
                    min(p[0] for p in pts), max(p[0] for p in pts),
                    min(p[1] for p in pts), max(p[1] for p in pts),
                    min(p[2] for p in pts), max(p[2] for p in pts),
                )
                results.append((name, *bb))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world', type=Path, default=DEFAULT_WORLD)
    parser.add_argument('--check', action='store_true', help='Compare against installed WAREHOUSE_OBSTACLES')
    args = parser.parse_args()

    boxes = extract_boxes(args.world)
    by_name = {}
    for b in boxes:
        by_name.setdefault(b[0], []).append(b[1:])
        print(f"    ('{b[0]}', {b[1]:7.3f}, {b[2]:7.3f}, {b[3]:7.3f}, {b[4]:7.3f}, {b[5]:6.3f}, {b[6]:6.3f}),")

    if args.check:
        from husky_ur5_uncertainty.shelf_geometry import WAREHOUSE_OBSTACLES
        mismatches = 0
        for name, x0, x1, y0, y1, z0, z1 in WAREHOUSE_OBSTACLES:
            candidates = by_name.get(name, [])
            if not candidates:
                print(f'MISMATCH: {name} not found in SDF', file=sys.stderr)
                mismatches += 1
                continue
            ref = (x0, x1, y0, y1, z0, z1)
            best_d = min(max(abs(a - b) for a, b in zip(c, ref)) for c in candidates)
            if best_d > 0.002:
                print(f'MISMATCH: {name} max_delta={best_d:.3f} m', file=sys.stderr)
                mismatches += 1
        sys.exit(1 if mismatches else 0)


if __name__ == '__main__':
    main()
