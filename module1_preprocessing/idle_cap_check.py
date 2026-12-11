"""운영지표 공백 상한(--max-idle-min)을 정하기 위해, 상한 없이 계산한 하차 후 공백 분포를 본다.

- 30분 구간별 분포(대기 봉우리와 휴무 봉우리 사이의 골을 찾기 위함)
- 하차 구역별(공항 76, 도심 8·32, 나머지) 120분 초과 비율
- 하차 시각(시)별 120분 초과 비율(심야에 몰리면 근무 종료로 해석)

사용 예:
    python module1_preprocessing/idle_cap_check.py
"""
import sys

import numpy as np
import pandas as pd

from clean import clean_trips, load_raw


def main() -> int:
    _, idle, _, _ = clean_trips(load_raw(), max_idle_min=float("inf"))
    m = idle["idle_min"]
    print(f"상한 없이 계산한 경과시간 {len(m):,}개")

    print("\n== 30분 구간별 분포 (0~12시간) ==")
    bins = list(range(0, 721, 30)) + [np.inf]
    h = pd.cut(m, bins, right=False).value_counts(sort=False)
    for k, n in h.items():
        print(f"  {str(k):<16} {n:>10,}  {n / len(m):6.2%}  {'#' * int(200 * n / len(m))}")

    print("\n== 하차 구역별 공백 비율 ==")
    z = idle["dropoff_community_area"].astype("float")
    grp = np.select([z == 76, z == 56, z.isin([8, 32])], ["76 오헤어", "56 미드웨이", "8·32 도심"], "그 외")
    t = pd.DataFrame({"g": grp, "m": m.values})
    r = t.groupby("g")["m"].agg(
        n="size", 중앙값="median",
        초과120=lambda x: (x > 120).mean(), 초과180=lambda x: (x > 180).mean(),
        초과360=lambda x: (x > 360).mean())
    print(r.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n== 하차 시각(시)별 120분 초과 비율 ==")
    hr = idle["trip_end_timestamp"].dt.hour
    s = (m > 120).groupby(hr).mean()
    print("  " + ", ".join(f"{k}시={v:.0%}" for k, v in s.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
