"""원시 운행 기록의 알려진 결함을 판정하고, 결함마다 처리 방법과 처리한 행 수를 기록한다.

두 가지 용도로 쓸 행을 따로 고른다.
- 승차 건수(demand): 운행 시작 구역과 시작 시각으로 센다.
- 차량 운영지표(idle): 같은 taxi_id 의 하차 후 다음 승차까지 경과시간(분), 하차 구역과 하차 시각 기준.

블록 5 집계 스크립트는 load_raw(), clean_trips() 를 import 해서 재사용한다.

사용 예:
    python module1_preprocessing/clean.py                 # 기본 공백 상한 120분
    python module1_preprocessing/clean.py --max-idle-min 180
출력:
    data/defect_log.csv                (결함별 처리 방법과 행 수, 저장소에 올림)
    data/interim/trips_clean.parquet   (승차 건수용 행, gitignore)
    data/interim/idle_gaps.parquet     (운영지표용 경과시간, gitignore)
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
LOG_PATH = ROOT / "data" / "defect_log.csv"

USECOLS = [
    "trip_id", "taxi_id", "trip_start_timestamp", "trip_end_timestamp",
    "trip_seconds", "trip_miles", "pickup_community_area",
    "dropoff_community_area", "fare", "payment_type",
]
MAX_TRIP_SEC = 3 * 3600   # 이보다 긴 운행은 표시만 하고 유지
MAX_MILES = 100
MAX_MPH = 80
MAX_FARE = 500


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    files = sorted(raw_dir.glob("trips_20??-??.csv"))  # _sample 파일 제외
    if not files:
        sys.exit(f"원시 파일이 없습니다: {raw_dir}")
    df = pd.concat(
        [pd.read_csv(p, usecols=USECOLS,
                     dtype={"trip_id": "string", "taxi_id": "string", "payment_type": "string"})
         for p in files],
        ignore_index=True,
    )
    for c in ["trip_start_timestamp", "trip_end_timestamp"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    for c in ["trip_seconds", "trip_miles", "fare"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["pickup_community_area", "dropoff_community_area"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    return df


def clean_trips(df: pd.DataFrame, max_idle_min: float = 120):
    """반환: (demand 행 DataFrame, idle 경과시간 DataFrame, 결함 로그 DataFrame)"""
    N = len(df)
    s, e = df["trip_start_timestamp"], df["trip_end_timestamp"]
    sec, mi, fare = df["trip_seconds"], df["trip_miles"], df["fare"]

    f = pd.DataFrame(index=df.index)
    f["pickup_na"] = df["pickup_community_area"].isna()
    f["dropoff_na"] = df["dropoff_community_area"].isna()
    f["taxi_na"] = df["taxi_id"].isna()
    f["end_na"] = e.isna()
    f["end_lt_start"] = e < s
    f["sec_bad"] = sec.isna() | (sec <= 0)
    f["non_trip"] = f["sec_bad"] & (mi.isna() | (mi == 0))          # 시간도 거리도 없음
    f["sec_long"] = sec > MAX_TRIP_SEC
    f["miles_bad"] = mi.isna() | (mi > MAX_MILES) | ((sec > 0) & (mi / (sec / 3600) > MAX_MPH))
    f["fare_bad"] = fare.isna() | (fare <= 0) | (fare > MAX_FARE)

    # 승차 건수에 쓰는 행: 시작 구역이 있고, 실제 운행으로 볼 수 있는 행
    demand_drop = f["pickup_na"] | f["non_trip"] | f["end_lt_start"]
    demand = df.loc[~demand_drop, ["trip_id", "taxi_id", "trip_start_timestamp",
                                   "pickup_community_area"]].copy()

    # 운영지표: 차량과 시각이 온전한 운행만으로 택시별 순서를 만든 뒤 다음 승차까지 경과시간 계산
    base_ok = ~(f["taxi_na"] | f["end_na"] | f["end_lt_start"] | f["non_trip"])
    b = df.loc[base_ok, ["taxi_id", "trip_start_timestamp", "trip_end_timestamp",
                         "dropoff_community_area"]].sort_values(
        ["taxi_id", "trip_start_timestamp", "trip_end_timestamp"])
    b["next_start"] = b.groupby("taxi_id", sort=False)["trip_start_timestamp"].shift(-1)
    b["idle_min"] = (b["next_start"] - b["trip_end_timestamp"]).dt.total_seconds() / 60
    g = pd.DataFrame(index=b.index)
    g["no_next"] = b["next_start"].isna()
    g["overlap"] = b["idle_min"] < 0
    g["too_long"] = b["idle_min"] > max_idle_min
    g["dropoff_na"] = b["dropoff_community_area"].isna()
    idle_ok = ~(g["no_next"] | g["overlap"] | g["too_long"] | g["dropoff_na"])
    idle = b.loc[idle_ok, ["taxi_id", "trip_end_timestamp", "dropoff_community_area",
                           "idle_min"]].copy()

    def n(mask) -> int:
        return int(mask.sum())

    rows = [
        # 결함, 판정 기준, 해당 행 수, 처리 방법, 승차 건수 제외, 운영지표 제외
        ("시작 구역 결측", "pickup_community_area 빈 값", n(f["pickup_na"]),
         "승차 건수 표에서 제외(구역 매핑 불가)", "예", "아니오"),
        ("하차 구역 결측", "dropoff_community_area 빈 값", n(f["dropoff_na"]),
         "운영지표에서 제외(하차 구역 기준 집계 불가), 승차 건수는 유지", "아니오", "예"),
        ("taxi_id 결측", "taxi_id 빈 값", n(f["taxi_na"]),
         "운영지표에서 제외(차량 연결 불가), 승차 건수는 유지", "아니오", "예"),
        ("종료 시각 결측", "trip_end_timestamp 빈 값", n(f["end_na"]),
         "운영지표에서 제외, 승차 건수는 유지", "아니오", "예"),
        ("종료 < 시작", "trip_end_timestamp < trip_start_timestamp", n(f["end_lt_start"]),
         "기록 자체를 믿기 어려워 두 용도 모두 제외", "예", "예"),
        ("운행 시간 0 이하 또는 결측", "trip_seconds <= 0 또는 빈 값", n(f["sec_bad"]),
         "거리도 0이면 아래 '실운행 아님'으로 제외, 거리가 있으면 유지", "일부", "일부"),
        ("실운행 아님 추정", "trip_seconds <= 0(또는 빈 값) 그리고 trip_miles = 0(또는 빈 값)",
         n(f["non_trip"]), "취소나 시험 기록으로 보고 두 용도 모두 제외", "예", "예"),
        ("긴 운행", f"trip_seconds > {MAX_TRIP_SEC}", n(f["sec_long"]),
         "표시만 하고 유지(시작 시각과 구역은 유효)", "아니오", "아니오"),
        ("거리 이상", f"trip_miles 빈 값, > {MAX_MILES}, 또는 평균 속도 > {MAX_MPH} mph",
         n(f["miles_bad"]), "분석에 쓰지 않는 열이라 유지", "아니오", "아니오"),
        ("요금 이상", f"fare 빈 값, <= 0, 또는 > {MAX_FARE}", n(f["fare_bad"]),
         "분석에 쓰지 않는 열이라 유지", "아니오", "아니오"),
        ("같은 택시 운행 겹침", "다음 승차 시작 < 이번 하차", n(g["overlap"]),
         "그 경과시간을 운영지표에서 제외", "아니오", "예"),
        ("긴 공백(근무 종료 추정)", f"하차 후 다음 승차까지 > {max_idle_min:g}분", n(g["too_long"]),
         "그 경과시간을 운영지표에서 제외(대기가 아니라 휴무로 봄)", "아니오", "예"),
        ("다음 운행 없음", "택시의 기간 내 마지막 운행", n(g["no_next"]),
         "경과시간을 정의할 수 없어 운영지표에서 제외", "아니오", "예"),
        ("시각 15분 반올림", "시작과 종료 시각이 15분 배수", n(s.notna()),
         "처리 불가 한계로 기록(경과시간 0분 다수, 구간 길이는 15분 이상)", "아니오", "아니오"),
        ("호출 시각 열 없음", "열 자체가 없음", N,
         "승객 대기시간 대신 차량 운영지표를 예측", "아니오", "아니오"),
        ("승차 건수 ≠ 호출 수요", "취소, 미배차 호출 기록 없음", N,
         "처리 불가 한계로 기록", "아니오", "아니오"),
    ]
    log = pd.DataFrame(rows, columns=["결함", "판정 기준", "해당 행 수", "처리 방법",
                                      "승차 건수 제외", "운영지표 제외"])
    log["전체 대비"] = (log["해당 행 수"] / N).map(lambda x: f"{x:.3%}")

    summary = {
        "원시 행 수": N,
        "승차 건수용 행 수": len(demand),
        "승차 건수에서 제외한 행 수": n(demand_drop),
        "운영지표 계산 대상 운행 수": n(base_ok),
        "운영지표 경과시간 수": len(idle),
    }
    return demand, idle, log, summary


def main() -> int:
    ap = argparse.ArgumentParser(description="결함 판정과 처리 행 수 집계")
    ap.add_argument("--max-idle-min", type=float, default=120,
                    help="이 값(분)을 넘는 하차 후 공백은 운영지표에서 제외")
    args = ap.parse_args()

    df = load_raw()
    demand, idle, log, summary = clean_trips(df, args.max_idle_min)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    print(log[["결함", "해당 행 수", "전체 대비", "승차 건수 제외", "운영지표 제외"]]
          .to_string(index=False))
    print()
    for k, v in summary.items():
        print(f"{k}: {v:,}")
    # 행 수 대조: 원시 = 사용 + 제외
    assert summary["원시 행 수"] == summary["승차 건수용 행 수"] + summary["승차 건수에서 제외한 행 수"]
    print("행 수 대조(원시 = 사용 + 제외): 통과")
    print("운영지표 경과시간(분) 분위수: "
          + ", ".join(f"q{q:g}={v:.0f}" for q, v in
                      idle["idle_min"].quantile([0.25, 0.5, 0.75, 0.9, 0.99]).items()))

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(LOG_PATH, index=False, encoding="utf-8-sig")
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    demand.to_parquet(INTERIM_DIR / "trips_clean.parquet", index=False)
    idle.to_parquet(INTERIM_DIR / "idle_gaps.parquet", index=False)
    print(f"저장: {LOG_PATH.relative_to(ROOT)}, data/interim/trips_clean.parquet, "
          f"data/interim/idle_gaps.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
