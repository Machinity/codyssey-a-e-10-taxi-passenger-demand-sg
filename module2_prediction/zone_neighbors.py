"""커뮤니티 구역 경계로 이웃 구역 표를 만든다 (요구 8.2: 구역 번호만 있으면 이웃 구역 표가 필요).

입력:
    data/zone_interval_stats.csv   순위 1~20 구역 (블록 4)
    시카고 포털 'Boundaries - Community Areas' (igwz-8jzy) GeoJSON
        처음 실행 때 내려받아 data/raw/community_areas.geojson 에 저장한다 (data/raw 는 .gitignore).
출력:
    data/zone_neighbors.csv   구역, 순서, 이웃 구역, 관계, 중심점 거리(km)
        순서 0 은 자기 자신. 1~K 는 상위 20개 안의 이웃:
        먼저 경계를 공유하는 구역(관계=경계 공유)을 중심점이 가까운 순서로,
        K 개가 안 되면 경계는 안 닿지만 중심점이 가장 가까운 상위 20개 구역(관계=가까운 구역으로 채움)으로 채운다.

경계 공유 판단: 두 구역의 꼭짓점 가운데 서로 TOL_M(20 m) 안에 있는 점이 2개 이상이면 경계를 공유한다고 본다.
(같은 원본에서 나온 구역 경계는 맞닿는 선의 꼭짓점이 같다. 꼭짓점 1개만 닿으면 모서리만 닿은 것으로 보고 뺀다.)

사용 예:
    python module2_prediction/zone_neighbors.py          # K=4
    python module2_prediction/zone_neighbors.py --k 6
"""
import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "data" / "zone_interval_stats.csv"
RAW = ROOT / "data" / "raw" / "community_areas.geojson"
OUT = ROOT / "data" / "zone_neighbors.csv"
URL = "https://data.cityofchicago.org/resource/igwz-8jzy.geojson"
TOP_N = 20
TOL_M = 20.0
LAT0 = 41.84                        # 시카고 중심 위도. 경위도를 m 로 바꿀 때 쓴다
M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LNG = 111_320.0 * np.cos(np.radians(LAT0))


def download() -> None:
    RAW.parent.mkdir(parents=True, exist_ok=True)
    headers = {}
    if os.environ.get("SOCRATA_APP_TOKEN"):
        headers["X-App-Token"] = os.environ["SOCRATA_APP_TOKEN"]
    r = requests.get(URL, params={"$limit": 1000}, headers=headers, timeout=60)
    r.raise_for_status()
    RAW.write_bytes(r.content)
    print(f"내려받음: {URL} → {RAW.relative_to(ROOT)} ({len(r.content):,} bytes, {date.today()})")


def area_number(props: dict) -> int:
    # 포털 버전에 따라 열 이름이 area_numbe / area_num_1 등으로 다르다
    for k in ["area_numbe", "area_num_1", "area_number", "AREA_NUMBE"]:
        if props.get(k) not in (None, ""):
            return int(float(props[k]))
    raise KeyError(f"구역 번호 열을 찾지 못함: {list(props)}")


def load_polygons() -> dict[int, tuple[str, np.ndarray]]:
    gj = json.loads(RAW.read_text(encoding="utf-8"))
    out = {}
    for f in gj["features"]:
        props, geom = f["properties"], f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        pts = np.array([xy[:2] for poly in polys for ring in poly for xy in ring], dtype=float)  # (경도, 위도)
        name = props.get("community") or props.get("COMMUNITY") or ""
        out[area_number(props)] = (str(name).title(), pts)
    return out


def to_m(pts: np.ndarray) -> np.ndarray:
    return np.c_[(pts[:, 0]) * M_PER_DEG_LNG, (pts[:, 1]) * M_PER_DEG_LAT]


def adjacency(polys: dict) -> dict[int, set[int]]:
    ids = sorted(polys)
    m = {z: to_m(polys[z][1]) for z in ids}
    trees = {z: cKDTree(m[z]) for z in ids}
    box = {z: (m[z].min(0) - TOL_M, m[z].max(0) + TOL_M) for z in ids}
    adj = {z: set() for z in ids}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            (alo, ahi), (blo, bhi) = box[a], box[b]
            if np.any(ahi < blo) or np.any(bhi < alo):
                continue
            close = trees[b].query(m[a], distance_upper_bound=TOL_M)[0]
            if np.isfinite(close).sum() >= 2:
                adj[a].add(b)
                adj[b].add(a)
    return adj


def main() -> int:
    ap = argparse.ArgumentParser(description="이웃 구역 표 만들기")
    ap.add_argument("--k", type=int, default=4, help="구역마다 붙일 이웃 수 (자기 자신 제외)")
    ap.add_argument("--redownload", action="store_true")
    args = ap.parse_args()

    if args.redownload or not RAW.exists():
        download()
    polys = load_polygons()
    print(f"경계: {len(polys)}개 구역 ({RAW.relative_to(ROOT)})")
    if len(polys) != 77:
        print(f"주의: 커뮤니티 구역은 77개여야 하는데 {len(polys)}개다")

    st = pd.read_csv(STATS, encoding="utf-8-sig")
    top = st.sort_values("순위").head(TOP_N)["구역"].astype(int).tolist()
    missing = [z for z in top if z not in polys]
    if missing:
        sys.exit(f"경계에 없는 구역: {missing}")

    adj = adjacency(polys)
    deg = pd.Series({z: len(v) for z, v in adj.items()})
    print(f"경계 공유 이웃 수(77개 전체): 평균 {deg.mean():.1f}, 최소 {deg.min()}, 최대 {deg.max()}")
    # 중심점: 꼭짓점 평균 (구역 간 거리 순서를 정하는 데만 쓴다)
    cen = {z: to_m(polys[z][1]).mean(0) for z in polys}

    rows, summary = [], []
    for z in top:
        others = [o for o in top if o != z]
        dist = {o: float(np.linalg.norm(cen[z] - cen[o]) / 1000) for o in others}
        touch = sorted([o for o in others if o in adj[z]], key=dist.get)
        fill = sorted([o for o in others if o not in adj[z]], key=dist.get)
        chosen = [(o, "경계 공유") for o in touch[:args.k]]
        chosen += [(o, "가까운 구역으로 채움") for o in fill[:args.k - len(chosen)]]
        rows.append({"구역": z, "순서": 0, "이웃 구역": z, "관계": "자기 자신", "중심점 거리(km)": 0.0})
        for i, (o, rel) in enumerate(chosen, 1):
            rows.append({"구역": z, "순서": i, "이웃 구역": o, "관계": rel, "중심점 거리(km)": round(dist[o], 2)})
        summary.append({"구역": z, "이름": polys[z][0], "경계 공유(77개 중)": len(adj[z]),
                        "경계 공유(상위 20 안)": len(touch),
                        "고른 이웃": ", ".join(f"{o}{'' if r == '경계 공유' else '*'}" for o, r in chosen)})

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\n이웃 구역 표 요약 (K={args.k}, * = 경계는 안 닿아 중심점이 가까운 구역으로 채움)")
    print(pd.DataFrame(summary).to_markdown(index=False))
    n_fill = int((out["관계"] == "가까운 구역으로 채움").sum())
    print(f"\n이웃 칸 {TOP_N * args.k}개 중 경계 공유 {TOP_N * args.k - n_fill}개, 가까운 구역으로 채움 {n_fill}개")
    print(f"저장: {OUT.relative_to(ROOT)} ({len(out)}행)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
