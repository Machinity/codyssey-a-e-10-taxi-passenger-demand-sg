"""공간 단위와 구간 길이를 정하기 위한 분포 표를 만든다 (요구 2).

블록 3에서 만든 정제 결과(data/interim/*.parquet)를 읽어,
구간 길이 후보(15, 30, 60분)마다 77개 커뮤니티 구역 × 전체 구간의 빈 칸을 0으로 채운 격자 위에서
- 승차 0건 구간 비율 (전체, 구역별 분포)
- 구간당 평균 승차 건수와 분산/평균 비 (0이 많은 셈 데이터인지 확인)
- 운영지표 빈 칸 비율 (하차가 없어 경과시간 평균을 정의할 수 없는 칸)
을 계산한다. 승차 상위 K개 구역만 쓸 때의 값도 함께 본다.

구역은 pickup_community_area(1~77) 번호를 그대로 쓴다. 위도·경도 열은 받지 않았다
(데이터 사전상 구역 또는 인구조사 구역의 중심점이라 H3 로 나눠도 해상도가 늘지 않음).

사용 예:
    python module1_preprocessing/interval_stats.py
출력:
    표준 출력: 구간 길이별 요약 표, 상위 K 구역 표, 시간대별 0건 비율 표
    data/zone_interval_stats.csv : 구역별 승차 건수, 누적 비중, 구간 길이별 0건 비율 (77행)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERIM_DIR = ROOT / "data" / "interim"
OUT_PATH = ROOT / "data" / "zone_interval_stats.csv"

START = pd.Timestamp("2026-05-01 00:00:00")
END = pd.Timestamp("2026-11-01 00:00:00")   # 끝은 포함하지 않음
ZONES = np.arange(1, 78)                     # 시카고 커뮤니티 구역 1~77
LENGTHS = [15, 30, 60]                       # 구간 길이 후보(분). 시각이 15분 반올림이라 15분 미만은 의미 없음
TOP_K = [10, 20, 30, 40, 50, 77]


def grid_counts(times: pd.Series, zones: pd.Series, minutes: int) -> pd.DataFrame:
    """구역 × 구간 격자(빈 칸 0)를 넓은 표로 반환: 행 = 구간 시작 시각, 열 = 구역."""
    slots = pd.date_range(START, END, freq=f"{minutes}min", inclusive="left")
    key = times.dt.floor(f"{minutes}min")
    c = pd.crosstab(key, zones.astype("int64"))
    return c.reindex(index=slots, columns=ZONES, fill_value=0)


def main() -> int:
    demand = pd.read_parquet(INTERIM_DIR / "trips_clean.parquet",
                             columns=["trip_start_timestamp", "pickup_community_area"])
    idle = pd.read_parquet(INTERIM_DIR / "idle_gaps.parquet",
                           columns=["trip_end_timestamp", "dropoff_community_area"])

    # 범위 점검: 기간 밖 시각, 1~77 밖 구역
    d_in = demand["trip_start_timestamp"].between(START, END, inclusive="left")
    z_ok = demand["pickup_community_area"].isin(ZONES)
    print(f"승차 건수용 행 {len(demand):,} (기간 밖 {(~d_in).sum():,}, 구역 범위 밖 {(~z_ok).sum():,})")
    demand = demand[d_in & z_ok]
    i_in = idle["trip_end_timestamp"].between(START, END, inclusive="left")
    print(f"운영지표 경과시간 {len(idle):,} (하차 시각이 기간 밖 {(~i_in).sum():,}, 이 표에서만 제외)")
    idle = idle[i_in]

    share = (demand["pickup_community_area"].value_counts()
             .reindex(ZONES, fill_value=0).sort_values(ascending=False))
    order = share.index.to_numpy()          # 승차 많은 순 구역 번호
    zones_tbl = pd.DataFrame({"구역": order, "승차 건수": share.to_numpy()})
    zones_tbl["비중"] = zones_tbl["승차 건수"] / zones_tbl["승차 건수"].sum()
    zones_tbl["누적 비중"] = zones_tbl["비중"].cumsum()
    zones_tbl["순위"] = np.arange(1, len(order) + 1)

    summary, topk_rows, hour_rows = [], [], {}
    for m in LENGTHS:
        g = grid_counts(demand["trip_start_timestamp"], demand["pickup_community_area"], m)
        gi = grid_counts(idle["trip_end_timestamp"], idle["dropoff_community_area"], m)
        assert int(g.to_numpy().sum()) == len(demand), "격자 합계와 행 수가 다름"
        n_slot = len(g)
        zero_by_zone = (g == 0).mean()                     # 구역별 0건 비율
        idle_empty_by_zone = (gi == 0).mean()              # 구역별 운영지표 빈 칸 비율
        v = g.to_numpy().ravel()
        summary.append({
            "구간(분)": m,
            "구간 수": n_slot,
            "격자 칸 수": g.size,
            "0건 비율": (v == 0).mean(),
            "구역별 0건 비율 중앙값": zero_by_zone.median(),
            "0건≥50% 구역": int((zero_by_zone >= 0.5).sum()),
            "0건≥90% 구역": int((zero_by_zone >= 0.9).sum()),
            "칸당 평균": v.mean(),
            "분산/평균": v.var() / v.mean(),
            "운영지표 빈 칸": (gi.to_numpy() == 0).mean(),
        })
        zones_tbl[f"0건 비율_{m}분"] = zero_by_zone.reindex(order).to_numpy()
        zones_tbl[f"운영지표 빈 칸_{m}분"] = idle_empty_by_zone.reindex(order).to_numpy()
        zones_tbl[f"칸당 평균_{m}분"] = g.mean().reindex(order).to_numpy()

        for k in TOP_K:
            sel = order[:k]
            topk_rows.append({"상위 K": k, "구간(분)": m,
                              "승차 비중": zones_tbl["비중"].iloc[:k].sum(),
                              "0건 비율": (g[sel] == 0).to_numpy().mean(),
                              "운영지표 빈 칸": (gi[sel] == 0).to_numpy().mean(),
                              "학습 행 수": k * n_slot})

        # 하루 시간대(4시간 묶음)별 0건 비율, 전체 77구역
        hb = (g.index.hour // 4) * 4
        hour_rows[f"{m}분"] = (g == 0).groupby(hb).mean().mean(axis=1)

    pd.set_option("display.width", 200)
    fmt_pct = lambda x: f"{x:.1%}"
    s = pd.DataFrame(summary)
    for c in ["0건 비율", "구역별 0건 비율 중앙값", "운영지표 빈 칸"]:
        s[c] = s[c].map(fmt_pct)
    for c in ["칸당 평균", "분산/평균"]:
        s[c] = s[c].map(lambda x: f"{x:.2f}")
    print("\n== 구간 길이별 요약 (77개 구역, 빈 칸 0 채움) ==")
    print(s.to_string(index=False))

    t = pd.DataFrame(topk_rows)
    t["승차 비중"] = t["승차 비중"].map(fmt_pct)
    t["0건 비율"] = t["0건 비율"].map(fmt_pct)
    t["운영지표 빈 칸"] = t["운영지표 빈 칸"].map(fmt_pct)
    t["학습 행 수"] = t["학습 행 수"].map(lambda x: f"{x:,}")
    print("\n== 승차 상위 K개 구역만 쓸 때 ==")
    print(t.pivot(index=["상위 K", "승차 비중"], columns="구간(분)",
                  values=["0건 비율", "운영지표 빈 칸", "학습 행 수"]).to_string())

    h = pd.DataFrame(hour_rows)
    h.index = [f"{i:02d}~{i + 4:02d}시" for i in h.index]
    print("\n== 시간대별 0건 비율 (77개 구역 평균) ==")
    print(h.map(fmt_pct).to_string())

    show = ["순위", "구역", "승차 건수", "누적 비중", "칸당 평균_15분",
            "0건 비율_15분", "0건 비율_30분", "0건 비율_60분", "운영지표 빈 칸_15분"]
    z = zones_tbl[show].copy()
    for c in ["누적 비중", "0건 비율_15분", "0건 비율_30분", "0건 비율_60분", "운영지표 빈 칸_15분"]:
        z[c] = z[c].map(fmt_pct)
    z["칸당 평균_15분"] = z["칸당 평균_15분"].map(lambda x: f"{x:.2f}")
    print("\n== 구역별 (상위 15개와 하위 5개) ==")
    print(pd.concat([z.head(15), z.tail(5)]).to_string(index=False))

    zones_tbl.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT_PATH.relative_to(ROOT)} ({len(zones_tbl)}행)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
