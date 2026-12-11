"""구역별 구간별 승차 건수 표와 차량 운영지표 표를 만든다 (요구 2.4, 4.1).

블록 4 결정: 30분 구간 × 승차 상위 20개 커뮤니티 구역.
- 상위 20개 구역은 data/zone_interval_stats.csv 의 `순위` 1~20 에서 읽는다.
- 승차 건수: 운행 시작 구역 + 시작 시각을 30분으로 내림한 구간에서 센다.
  빈 칸(그 구간에 승차가 없음)은 0으로 채워 격자 전체(20구역 × 8,832구간)를 저장한다.
- 차량 운영지표: 같은 택시의 하차 후 다음 승차까지 경과시간(분)의 평균.
  하차 구역 + 하차 시각을 30분으로 내림한 구간 기준. 관측이 없는 칸은 평균을 정의할 수 없으므로
  행을 만들지 않는다(0으로 채우지 않음). 승객 대기시간으로 해석하지 않는다.

입력 (먼저 실행: download.py → clean.py --max-idle-min 180 → interval_stats.py):
    data/interim/trips_clean.parquet   승차 건수용 행
    data/interim/idle_gaps.parquet     운영지표용 경과시간
    data/zone_interval_stats.csv       구역 순위
출력 (모두 저장소에 올리는 집계 표):
    data/demand_table.csv   구역, 구간 시작 시각, 승차 건수
    data/idle_table.csv     구역, 구간 시작 시각, 운영지표 평균(분), 경과시간 수

사용 예:
    python module1_preprocessing/build_table.py
    python module1_preprocessing/build_table.py --top-k 20 --minutes 30
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERIM_DIR = ROOT / "data" / "interim"
STATS_PATH = ROOT / "data" / "zone_interval_stats.csv"
DEMAND_OUT = ROOT / "data" / "demand_table.csv"
IDLE_OUT = ROOT / "data" / "idle_table.csv"

START = pd.Timestamp("2026-05-01 00:00:00")
END = pd.Timestamp("2026-11-01 00:00:00")   # 끝은 포함하지 않음
TIME_FMT = "%Y-%m-%d %H:%M:%S"


def top_zones(k: int) -> list[int]:
    stats = pd.read_csv(STATS_PATH, encoding="utf-8-sig")
    zones = stats.sort_values("순위").head(k)["구역"].astype(int).tolist()
    if len(zones) != k:
        sys.exit(f"{STATS_PATH.name} 에 구역이 {len(zones)}개뿐입니다")
    return zones


def main() -> int:
    ap = argparse.ArgumentParser(description="구역별 구간별 승차 건수 표와 운영지표 표 생성")
    ap.add_argument("--top-k", type=int, default=20, help="승차 상위 몇 개 구역을 쓸지")
    ap.add_argument("--minutes", type=int, default=30, help="구간 길이(분)")
    args = ap.parse_args()
    freq = f"{args.minutes}min"

    for p in [INTERIM_DIR / "trips_clean.parquet", INTERIM_DIR / "idle_gaps.parquet", STATS_PATH]:
        if not p.exists():
            sys.exit(f"입력이 없습니다: {p.relative_to(ROOT)} (clean.py, interval_stats.py 먼저 실행)")

    zones = top_zones(args.top_k)
    slots = pd.date_range(START, END, freq=freq, inclusive="left")
    print(f"구역 {len(zones)}개: {zones}")
    print(f"구간 {args.minutes}분 × {len(slots):,}개 ({slots[0]} ~ {slots[-1]})")

    # ---------- 승차 건수 ----------
    d = pd.read_parquet(INTERIM_DIR / "trips_clean.parquet",
                        columns=["trip_start_timestamp", "pickup_community_area"])
    n_in = len(d)
    in_period = d["trip_start_timestamp"].between(START, END, inclusive="left")
    in_zone = d["pickup_community_area"].isin(zones)
    n_out_period = int((~in_period).sum())
    n_out_zone = int((in_period & ~in_zone).sum())
    d = d[in_period & in_zone]
    n_used = len(d)

    d = d.assign(slot=d["trip_start_timestamp"].dt.floor(freq),
                 zone=d["pickup_community_area"].astype("int64"))
    cnt = d.groupby(["zone", "slot"]).size()
    grid = pd.MultiIndex.from_product([zones, slots], names=["zone", "slot"])
    cnt = cnt.reindex(grid, fill_value=0)

    demand = pd.DataFrame({
        "구역": cnt.index.get_level_values("zone"),
        "구간 시작 시각": cnt.index.get_level_values("slot").strftime(TIME_FMT),
        "승차 건수": cnt.to_numpy().astype("int64"),
    })

    print("\n== 승차 건수 행 수 대조 ==")
    print(f"정제 후 승차 건수용 행        {n_in:>10,}")
    print(f"  - 기간 밖                   {n_out_period:>10,}")
    print(f"  - 상위 {args.top_k}개 밖 구역          {n_out_zone:>10,}")
    print(f"  = 표에 들어간 행            {n_used:>10,}")
    print(f"표의 승차 건수 합계           {demand['승차 건수'].sum():>10,}")
    assert n_in == n_out_period + n_out_zone + n_used, "제외 행 수 합이 맞지 않음"
    assert demand["승차 건수"].sum() == n_used, "표 합계와 사용 행 수가 다름"
    assert len(demand) == len(zones) * len(slots), "격자 행 수가 다름"
    assert not demand.duplicated(["구역", "구간 시작 시각"]).any(), "구역×구간 중복"
    print(f"표 행 수 {len(demand):,} = 구역 {len(zones)} × 구간 {len(slots):,}: 통과")
    zero = (demand["승차 건수"] == 0).mean()
    print(f"0건 칸 비율 {zero:.1%}, 칸당 평균 {demand['승차 건수'].mean():.2f}, "
          f"최대 {demand['승차 건수'].max()}")

    # ---------- 차량 운영지표 ----------
    g = pd.read_parquet(INTERIM_DIR / "idle_gaps.parquet",
                        columns=["trip_end_timestamp", "dropoff_community_area", "idle_min"])
    m_in = len(g)
    g_period = g["trip_end_timestamp"].between(START, END, inclusive="left")
    g_zone = g["dropoff_community_area"].isin(zones)
    m_out_period = int((~g_period).sum())
    m_out_zone = int((g_period & ~g_zone).sum())
    g = g[g_period & g_zone]
    m_used = len(g)

    g = g.assign(slot=g["trip_end_timestamp"].dt.floor(freq),
                 zone=g["dropoff_community_area"].astype("int64"))
    agg = g.groupby(["zone", "slot"])["idle_min"].agg(["mean", "size"])
    idle = pd.DataFrame({
        "구역": agg.index.get_level_values("zone"),
        "구간 시작 시각": agg.index.get_level_values("slot").strftime(TIME_FMT),
        "운영지표 평균(분)": agg["mean"].round(2).to_numpy(),
        "경과시간 수": agg["size"].to_numpy().astype("int64"),
    }).sort_values(["구역", "구간 시작 시각"], ignore_index=True)

    print("\n== 운영지표 행 수 대조 ==")
    print(f"경과시간 전체                 {m_in:>10,}")
    print(f"  - 하차 시각이 기간 밖       {m_out_period:>10,}")
    print(f"  - 상위 {args.top_k}개 밖 하차 구역     {m_out_zone:>10,}")
    print(f"  = 표에 들어간 경과시간      {m_used:>10,}")
    print(f"표의 경과시간 수 합계         {idle['경과시간 수'].sum():>10,}")
    assert m_in == m_out_period + m_out_zone + m_used, "제외 수 합이 맞지 않음"
    assert idle["경과시간 수"].sum() == m_used, "표 합계와 사용 수가 다름"
    n_grid = len(zones) * len(slots)
    print(f"표 행 수 {len(idle):,} / 격자 {n_grid:,} (빈 칸 {1 - len(idle) / n_grid:.1%}, 0으로 채우지 않음)")
    w_mean = np.average(idle["운영지표 평균(분)"], weights=idle["경과시간 수"])
    print(f"운영지표 평균(분): 칸 평균의 중앙값 {idle['운영지표 평균(분)'].median():.1f}, "
          f"전체 가중 평균 {w_mean:.1f}")

    DEMAND_OUT.parent.mkdir(parents=True, exist_ok=True)
    demand.to_csv(DEMAND_OUT, index=False, encoding="utf-8-sig")
    idle.to_csv(IDLE_OUT, index=False, encoding="utf-8-sig")
    for p in [DEMAND_OUT, IDLE_OUT]:
        print(f"저장: {p.relative_to(ROOT)} ({p.stat().st_size / 1e6:.1f} MB)")

    # 다시 읽어 확인
    back = pd.read_csv(DEMAND_OUT, encoding="utf-8-sig")
    assert list(back.columns) == ["구역", "구간 시작 시각", "승차 건수"]
    assert back["승차 건수"].sum() == n_used
    print("저장 후 다시 읽기 확인: 통과")
    return 0


if __name__ == "__main__":
    sys.exit(main())
