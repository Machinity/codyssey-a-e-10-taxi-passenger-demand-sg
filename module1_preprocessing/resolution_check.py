"""15분과 30분 구간 길이가 예측 난이도에 주는 차이를 빠르게 확인한다 (요구 2 근거 보강).

승차 상위 20개 구역, 검증 후보 기간(2026-09)만 사용한다. 모델 없이 seasonal naive(1주 전 같은 구간)로
- 승차 건수: WAPE = sum|오차| / sum(실제) (구간 길이가 달라도 비교 가능한 상대 오차)
- 운영지표: 칸당 경과시간 개수 분포(1~2개뿐인 칸 비율)와 seasonal naive WAPE
를 비교한다. 테스트 기간(10월)은 쓰지 않는다.

사용 예:
    python module1_preprocessing/resolution_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERIM_DIR = ROOT / "data" / "interim"
START, END = pd.Timestamp("2026-05-01"), pd.Timestamp("2026-10-01")  # 10월(테스트) 제외
EVAL_START = pd.Timestamp("2026-09-01")
TOP_K = 20


def main() -> int:
    d = pd.read_parquet(INTERIM_DIR / "trips_clean.parquet",
                        columns=["trip_start_timestamp", "pickup_community_area"])
    i = pd.read_parquet(INTERIM_DIR / "idle_gaps.parquet",
                        columns=["trip_end_timestamp", "dropoff_community_area", "idle_min"])
    d = d[d["trip_start_timestamp"].between(START, END, inclusive="left")]
    i = i[i["trip_end_timestamp"].between(START, END, inclusive="left")]
    zones = d["pickup_community_area"].value_counts().index[:TOP_K].astype("int64")
    d = d[d["pickup_community_area"].isin(zones)]
    i = i[i["dropoff_community_area"].isin(zones)]

    rows = []
    for m in [15, 30]:
        slots = pd.date_range(START, END, freq=f"{m}min", inclusive="left")
        week = 7 * 24 * 60 // m
        # 승차 건수 격자와 1주 전 값
        c = (pd.crosstab(d["trip_start_timestamp"].dt.floor(f"{m}min"),
                         d["pickup_community_area"].astype("int64"))
             .reindex(index=slots, columns=zones, fill_value=0))
        pred = c.shift(week)
        ev = c.index >= EVAL_START
        a, p = c[ev].to_numpy(), pred[ev].to_numpy()
        # 운영지표 격자(평균, 개수)와 1주 전 값
        key = [i["trip_end_timestamp"].dt.floor(f"{m}min"), i["dropoff_community_area"].astype("int64")]
        g = i.groupby(key)["idle_min"].agg(["mean", "size"])
        mean = g["mean"].unstack().reindex(index=slots, columns=zones)
        cnt = g["size"].unstack().reindex(index=slots, columns=zones).fillna(0)
        ia, ip = mean[ev].to_numpy(), mean.shift(week)[ev].to_numpy()
        ok = ~np.isnan(ia) & ~np.isnan(ip)
        n_ev = cnt[ev].to_numpy()
        has = n_ev > 0
        rows.append({
            "구간(분)": m,
            "승차 칸당 평균": a.mean(),
            "승차 WAPE": np.abs(a - p).sum() / a.sum(),
            "운영지표 칸당 개수 중앙값": np.median(n_ev[has]),
            "1~2개뿐인 칸": ((n_ev >= 1) & (n_ev <= 2)).sum() / has.sum(),
            "운영지표 비교 가능 칸": ok.mean(),
            "운영지표 WAPE": np.abs(ia[ok] - ip[ok]).sum() / ia[ok].sum(),
        })

    r = pd.DataFrame(rows)
    for col in ["승차 WAPE", "1~2개뿐인 칸", "운영지표 비교 가능 칸", "운영지표 WAPE"]:
        r[col] = r[col].map(lambda x: f"{x:.1%}")
    r["승차 칸당 평균"] = r["승차 칸당 평균"].map(lambda x: f"{x:.2f}")
    pd.set_option("display.width", 200)
    print(f"상위 {TOP_K}개 구역, 평가 {EVAL_START.date()}~2026-09-30, seasonal naive(1주 전)")
    print(r.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
