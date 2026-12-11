"""data/raw/trips_YYYY-MM.csv 의 실제 값 분포를 데이터 사전의 열 설명과 대조하기 위해 점검한다.

정제는 하지 않고, 결함 후보(결측, 범위 밖 값, 앞뒤가 맞지 않는 값)마다 해당 행 수만 센다.
결과는 표준 출력으로 내고, 같은 내용을 data/interim/profile_raw.txt 에도 저장한다.

사용 예:
    python module1_preprocessing/profile_raw.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_PATH = ROOT / "data" / "interim" / "profile_raw.txt"

USECOLS = [
    "trip_id", "taxi_id", "trip_start_timestamp", "trip_end_timestamp",
    "trip_seconds", "trip_miles", "pickup_community_area",
    "dropoff_community_area", "fare", "payment_type",
]
QS = [0, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999, 1]

lines: list[str] = []


def out(s: str = "") -> None:
    print(s)
    lines.append(s)


def count(label: str, mask, total: int) -> None:
    n = int(np.asarray(mask).sum())
    out(f"  {label:<48} {n:>10,}  ({n / total:.3%})")


def load() -> pd.DataFrame:
    files = sorted(p for p in RAW_DIR.glob("trips_20??-??.csv"))  # _sample 파일 제외
    if not files:
        sys.exit(f"원시 파일이 없습니다: {RAW_DIR}")
    parts = []
    for p in files:
        d = pd.read_csv(
            p, usecols=USECOLS,
            dtype={"trip_id": "string", "taxi_id": "string", "payment_type": "string"},
        )
        d["source_month"] = p.stem.replace("trips_", "")
        out(f"  {p.name}: {len(d):,}행")
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    for c in ["trip_start_timestamp", "trip_end_timestamp"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    for c in ["trip_seconds", "trip_miles", "fare", "pickup_community_area", "dropoff_community_area"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def main() -> int:
    out("== 1. 파일과 행 수 ==")
    df = load()
    N = len(df)
    out(f"  합계 {N:,}행, 택시(taxi_id) {df['taxi_id'].nunique():,}대")

    out("\n== 2. 열별 결측 (빈 값 또는 숫자/시각 변환 실패) ==")
    for c in USECOLS:
        count(c, df[c].isna(), N)

    out("\n== 3. 식별자 ==")
    count("trip_id 중복 행(두 번째 이후)", df["trip_id"].duplicated(), N)

    out("\n== 4. 시각 ==")
    s, e = df["trip_start_timestamp"], df["trip_end_timestamp"]
    out(f"  시작 시각 범위: {s.min()} ~ {s.max()}")
    out(f"  종료 시각 범위: {e.min()} ~ {e.max()}")
    count("시작 시각이 15분 배수가 아님", s.notna() & ((s.dt.minute % 15 != 0) | (s.dt.second != 0)), N)
    count("종료 시각이 15분 배수가 아님", e.notna() & ((e.dt.minute % 15 != 0) | (e.dt.second != 0)), N)
    count("시작 월이 파일 월과 다름", s.dt.strftime("%Y-%m") != df["source_month"], N)
    count("종료 < 시작", e < s, N)
    count("종료 = 시작 (반올림 때문에 같은 15분)", e == s, N)

    out("\n== 5. trip_seconds (초) ==")
    ts = df["trip_seconds"]
    out("  분위수: " + ", ".join(f"q{q:g}={v:,.0f}" for q, v in ts.quantile(QS).items()))
    count("trip_seconds <= 0", ts <= 0, N)
    count("trip_seconds > 3시간(10,800)", ts > 3 * 3600, N)
    count("trip_seconds > 24시간(86,400)", ts > 24 * 3600, N)
    gap = (e - s).dt.total_seconds() - ts
    count("|(종료-시작) - trip_seconds| > 30분", gap.abs() > 1800, N)

    out("\n== 6. trip_miles (마일) ==")
    tm = df["trip_miles"]
    out("  분위수: " + ", ".join(f"q{q:g}={v:,.2f}" for q, v in tm.quantile(QS).items()))
    count("trip_miles == 0", tm == 0, N)
    count("trip_miles > 100", tm > 100, N)
    mph = tm / (ts / 3600)
    count("평균 속도 > 80 mph (trip_seconds > 0 인 행)", (ts > 0) & (mph > 80), N)

    out("\n== 7. fare (달러) ==")
    fa = df["fare"]
    out("  분위수: " + ", ".join(f"q{q:g}={v:,.2f}" for q, v in fa.quantile(QS).items()))
    count("fare <= 0", fa <= 0, N)
    count("fare > 500", fa > 500, N)

    out("\n== 8. 구역 (community area, 사전상 1~77) ==")
    for c in ["pickup_community_area", "dropoff_community_area"]:
        v = df[c]
        out(f"  {c}: 고유값 {v.nunique()}개, 최소 {v.min()}, 최대 {v.max()}")
        count(f"{c} 결측", v.isna(), N)
        count(f"{c} 1~77 밖", v.notna() & ~v.between(1, 77), N)
        count(f"{c} 정수 아님", v.notna() & (v % 1 != 0), N)
    top = df["pickup_community_area"].value_counts(normalize=True).head(5)
    out("  승차 상위 5개 구역 비중: " + ", ".join(f"{int(k)}={p:.1%}" for k, p in top.items()))

    out("\n== 9. payment_type ==")
    for k, n in df["payment_type"].value_counts(dropna=False).head(8).items():
        out(f"  {str(k):<20} {n:>10,}")

    out("\n== 10. 같은 택시의 연속 운행 (차량 운영지표용) ==")
    d = df.dropna(subset=["taxi_id", "trip_start_timestamp", "trip_end_timestamp"])
    d = d.sort_values(["taxi_id", "trip_start_timestamp", "trip_end_timestamp"])
    nxt = d.groupby("taxi_id", sort=False)["trip_start_timestamp"].shift(-1)
    idle_min = (nxt - d["trip_end_timestamp"]).dt.total_seconds() / 60
    has_next = idle_min.notna()
    out(f"  다음 운행이 있는 행 {int(has_next.sum()):,}")
    out("  하차 후 다음 승차까지(분) 분위수: "
        + ", ".join(f"q{q:g}={v:,.0f}" for q, v in idle_min[has_next].quantile(QS).items()))
    count("다음 승차 시작 < 이번 하차 (겹침)", idle_min < 0, N)
    count("경과 0분 (같은 15분으로 반올림)", idle_min == 0, N)
    count("경과 > 2시간", idle_min > 120, N)
    count("경과 > 6시간", idle_min > 360, N)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n저장: {OUT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
