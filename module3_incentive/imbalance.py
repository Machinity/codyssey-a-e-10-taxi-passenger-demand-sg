"""공급 신호와 수급 불균형 지표를 만든다 (요구 6.1~6.6).

공급 신호(후보 정의, 블록 14에서 사용자가 확정):
    결정 시각 t(구간 시작)에 구역 z의 공급 신호 =
    t 직전 N분 안에 z에서 하차했고(t-N <= 하차 시각 < t),
    하차 뒤 t까지 다음 승차 기록이 없는 택시(taxi_id) 수.
    - 결정 시각 전 기록(하차 시각 < t, 다음 승차 시각 >= t 라는 사실)만 쓴다.
    - 한 택시는 마지막 하차 구역 하나에만 잡힌다(중복 없음).
    - 예측 수요와 같은 구역(승차 상위 20개 커뮤니티 구역) × 30분 구간 단위.

지표:
    차이 = 예측 수요 − 공급 신호
    비율 = 예측 수요 / (공급 신호 + 1)        (공급 0인 칸에서 나누기 0을 피하려고 1을 더함)
    공급 부족량 = max(예측 수요 − 공급 신호, 0)  (요구 6.5, 지표를 비율로 정해도 이 값으로 효과 계산)
예측 수요: data/interim/predictions.parquet 의 승차 건수, 테스트 기간, `XGBoost 규제 후` (음수는 0으로).

입력:
    data/raw/trips_*.csv                  원시 운행 기록 (처음 한 번만 읽어 아래 파일로 저장)
    data/interim/vehicle_trips.parquet    택시별 운행 순서 (없으면 원시에서 만든다)
    data/demand_table.csv                 실제 승차 건수 (--profile 에서 9월 근거용)
    data/interim/predictions.parquet      train_forecast.py --eval-test 산출물
출력:
    data/interim/imbalance.parquet        테스트 기간 구역 × 구간: 예측 수요, 공급 신호, 지표, 공급 부족량

사용 예:
    python module3_incentive/imbalance.py --profile            # N 후보별 근거 (검증 기간 9월만 사용)
    python module3_incentive/imbalance.py --window 30          # 확정한 N 으로 테스트 기간 지표 계산
    python module3_incentive/imbalance.py --window 30 --kind arrivals   # 정의 B 로 계산
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "module1_preprocessing"))
from clean import load_raw  # noqa: E402  (블록 3 원시 읽기 함수 재사용)

INTERIM = ROOT / "data" / "interim"
VT_PATH = INTERIM / "vehicle_trips.parquet"
DEMAND = ROOT / "data" / "demand_table.csv"
PRED = INTERIM / "predictions.parquet"
OUT = INTERIM / "imbalance.parquet"

T = "구간 시작 시각"
START = pd.Timestamp("2026-05-01 00:00:00")
END = pd.Timestamp("2026-11-01 00:00:00")
STEP = pd.Timedelta(minutes=30)
N_SLOTS = int((END - START) / STEP)            # 8,832
VAL = (pd.Timestamp("2026-09-01"), pd.Timestamp("2026-10-01"))
TEST = (pd.Timestamp("2026-10-01"), pd.Timestamp("2026-11-01"))
CANDIDATES = [15, 30, 45, 60, 90, 120, 180]
WATCH = [76, 8]                                 # 블록 12: 오차가 큰 구역(오헤어, 도심)


def table(df: pd.DataFrame) -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_integer_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].map(lambda v: f"{v:,}" if c != "구역" else str(v)).astype(object)
        elif pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype(float)
    return df.to_markdown(index=False, floatfmt=".3f")


def vehicle_trips() -> pd.DataFrame:
    """택시별 운행 순서: 하차 구역·시각과 다음 승차 시각·구역."""
    if VT_PATH.exists():
        return pd.read_parquet(VT_PATH)
    print("vehicle_trips.parquet 이 없어 원시 운행 기록에서 만든다 (처음 한 번, 몇 분 걸림)")
    df = load_raw()
    n_raw = len(df)
    s, e = df["trip_start_timestamp"], df["trip_end_timestamp"]
    sec, mi = df["trip_seconds"], df["trip_miles"]
    non_trip = (sec.isna() | (sec <= 0)) & (mi.isna() | (mi == 0))
    # clean.py 운영지표와 같은 기준: taxi_id, 종료 시각 있음, 종료 >= 시작, 실운행
    ok = df["taxi_id"].notna() & e.notna() & ~(e < s) & ~non_trip
    vt = df.loc[ok, ["taxi_id", "trip_start_timestamp", "trip_end_timestamp",
                     "pickup_community_area", "dropoff_community_area"]].rename(columns={
        "trip_start_timestamp": "승차 시각", "trip_end_timestamp": "하차 시각",
        "pickup_community_area": "승차 구역", "dropoff_community_area": "하차 구역"})
    vt = vt.sort_values(["taxi_id", "승차 시각", "하차 시각"]).reset_index(drop=True)
    g = vt.groupby("taxi_id", sort=False)
    vt["다음 승차 시각"] = g["승차 시각"].shift(-1)
    vt["다음 승차 구역"] = g["승차 구역"].shift(-1)
    print(f"원시 {n_raw:,}행 → 택시 순서 {len(vt):,}행 (clean.py 운영지표 대상 3,829,678행과 같아야 함)")
    VT_PATH.parent.mkdir(parents=True, exist_ok=True)
    vt.to_parquet(VT_PATH, index=False)
    return vt


def slot(ts: pd.Series) -> np.ndarray:
    """시각 → 30분 구간 번호(내림). 결측은 큰 값."""
    v = ((ts - START) / STEP).to_numpy(dtype="float64")
    return np.where(np.isnan(v), 1e9, np.floor(v))


def supply_signal(vt: pd.DataFrame, zones: list[int], n_min: int, kind: str = "idle"):
    """구역 × 결정 시각 공급 신호와, 그 가운데 다음 구간에 같은 구역에서 실제 승차한 택시 수.

    kind="idle"     (정의 A) 운행 i 가 결정 시각 t 의 공급으로 잡히는 조건:
                    하차 < t <= 하차 + N 이고 t <= 다음 승차 (t 까지 다음 승차 기록 없음).
                    다음 승차가 아직 없으면 t 시점에는 '승차 기록 없음' 이므로 조건을 만족한다.
    kind="arrivals" (정의 B) 하차 < t <= 하차 + N 인 하차를 모두 센다 (그 사이 다시 태웠어도 셈).
    """
    d = vt[vt["하차 구역"].isin(zones)]
    zi = d["하차 구역"].map({z: i for i, z in enumerate(zones)}).to_numpy(dtype=int)
    end = d["하차 시각"]
    nxt = d["다음 승차 시각"]
    first = slot(end) + 1                                     # 하차 시각보다 뒤의 첫 결정 시각
    lim_n = slot(end + pd.Timedelta(minutes=n_min))           # t <= 하차 + N
    lim_next = slot(nxt)                                      # t <= 다음 승차
    last = np.minimum(lim_n, lim_next) if kind == "idle" else lim_n
    keep = (last >= first) & (first < N_SLOTS) & (last >= 0)
    a = np.clip(first[keep], 0, N_SLOTS).astype(int)
    b = np.clip(last[keep], -1, N_SLOTS - 1).astype(int)
    diff = np.zeros((len(zones), N_SLOTS + 1))
    np.add.at(diff, (zi[keep], a), 1)
    np.add.at(diff, (zi[keep], b + 1), -1)
    supply = np.cumsum(diff, axis=1)[:, :N_SLOTS]

    # 다음 구간 [t, t+30분) 에 같은 구역에서 다시 승차한 택시 (정의가 맞는지 보는 근거)
    same = (d["다음 승차 구역"].to_numpy(dtype="float64") == d["하차 구역"].to_numpy(dtype="float64"))
    ts = lim_next
    hit = keep & same & (ts >= first) & (ts <= lim_n) & (ts < N_SLOTS)
    served = np.zeros((len(zones), N_SLOTS))
    np.add.at(served, (zi[hit], ts[hit].astype(int)), 1)
    return supply, served


def grid(zones: list[int], arr: np.ndarray, name: str) -> pd.DataFrame:
    times = START + STEP * np.arange(N_SLOTS)
    return pd.DataFrame({"구역": np.repeat(zones, N_SLOTS), T: np.tile(times, len(zones)),
                         name: arr.reshape(-1)})


def load_demand() -> tuple[pd.DataFrame, list[int]]:
    dm = pd.read_csv(DEMAND, encoding="utf-8-sig", parse_dates=[T])
    zones = dm.groupby("구역")["승차 건수"].sum().sort_values(ascending=False).index.astype(int).tolist()
    return dm, zones


def profile(vt: pd.DataFrame) -> None:
    dm, zones = load_demand()
    print(f"근거는 검증 기간 {VAL[0]:%Y-%m-%d} ~ {VAL[1] - pd.Timedelta(days=1):%Y-%m-%d} 만 쓴다 (테스트 10월 미사용)")

    # 1) 하차 후 다음 승차까지 경과시간 분포와 같은 구역 재승차 비율
    d = vt[vt["하차 구역"].isin(zones) & (vt["하차 시각"] >= VAL[0]) & (vt["하차 시각"] < VAL[1])].copy()
    gap = (d["다음 승차 시각"] - d["하차 시각"]).dt.total_seconds() / 60
    d = d[gap >= 0].assign(gap=gap[gap >= 0])                  # 다음 운행 없음(NaN), 겹침(음수) 제외
    bins = [-1, 0, 15, 30, 45, 60, 90, 120, 180, np.inf]
    labels = ["0", "15", "30", "45", "60", "75~90", "105~120", "135~180", "180 초과"]
    d["경과(분)"] = pd.cut(d["gap"], bins=bins, labels=labels)
    d["같은 구역"] = d["다음 승차 구역"] == d["하차 구역"]
    rows = []
    for lab, g in d.groupby("경과(분)", observed=False):
        r = {"경과(분)": lab, "경과시간 수": len(g), "비중": len(g) / len(d),
             "같은 구역 재승차": float(g["같은 구역"].mean()) if len(g) else np.nan}
        for z in WATCH:
            gz = g[g["하차 구역"] == z]
            r[f"구역 {z} 비중"] = len(gz) / max((d["하차 구역"] == z).sum(), 1)
            r[f"구역 {z} 같은 구역"] = float(gz["같은 구역"].mean()) if len(gz) else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    out["누적 비중"] = out["비중"].cumsum()
    print("\n[1] 상위 20개 구역 하차 → 같은 택시 다음 승차까지 경과시간 (9월, 시각 15분 반올림이라 15분 배수)")
    print(table(out[["경과(분)", "경과시간 수", "비중", "누적 비중", "같은 구역 재승차"]
                    + [c for c in out.columns if c.startswith("구역 ")]]))

    # 2) N 후보별 공급 신호 크기와 맞는 정도
    vs, ve = int((VAL[0] - START) / STEP), int((VAL[1] - START) / STEP)
    act = (dm.pivot(index="구역", columns=T, values="승차 건수").loc[zones].to_numpy()[:, vs:ve])
    rows = []
    for kind, n in [(k, n) for k in ["idle", "arrivals"] for n in CANDIDATES]:
        sup, srv = supply_signal(vt, zones, n, kind)
        sup, srv = sup[:, vs:ve], srv[:, vs:ve]
        r = {"정의": "A 대기" if kind == "idle" else "B 도착", "N(분)": n, "공급 신호 평균": sup.mean(), "실제 승차 평균": act.mean(),
             "공급/승차": sup.sum() / act.sum(),
             "정밀(다음 구간 같은 구역 승차/공급)": srv.sum() / max(sup.sum(), 1),
             "포착(그 승차/실제 승차)": srv.sum() / act.sum(),
             "부족 칸 비율(실제 승차 > 공급)": (act > sup).mean()}
        for z in WATCH:
            i = zones.index(z)
            r[f"구역 {z} 공급/승차"] = sup[i].sum() / act[i].sum()
            r[f"구역 {z} 포착"] = srv[i].sum() / act[i].sum()
        rows.append(r)
    print("\n[2] 정의 × N 후보별 공급 신호 (9월 20개 구역 × 1,440구간, 실제 승차 건수와 대조)")
    print("    A 대기: 결정 시각 전 N분 안 하차 + 그 뒤 결정 시각까지 승차 기록 없는 택시 수")
    print("    B 도착: 결정 시각 전 N분 안 하차 건수 (그 사이 다시 태웠어도 셈)")
    print("    정밀: 공급으로 센 택시 가운데 다음 30분 안에 같은 구역에서 실제로 승차한 비율")
    print("    포착: 실제 승차 가운데 그렇게 공급 신호에 잡혀 있던 택시가 태운 비율")
    print(table(pd.DataFrame(rows)))


def build(vt: pd.DataFrame, n_min: int, kind: str, show: pd.Timestamp) -> None:
    if not PRED.exists():
        sys.exit(f"{PRED.relative_to(ROOT)} 가 없습니다. train_forecast.py --eval-test 를 먼저 실행하세요.")
    _, zones = load_demand()
    p = pd.read_parquet(PRED)
    p = p[(p["예측 대상"] == "승차 건수") & (p["기간"].isin(["검증", "테스트"]))].copy()
    p["예측 수요"] = p["XGBoost 규제 후"].clip(lower=0)
    p["구역"] = p["구역"].astype(int)

    sup, _ = supply_signal(vt, zones, n_min, kind)
    g = grid(zones, sup, "공급 신호")
    m = p.merge(g, on=["구역", T], how="left", validate="1:1")
    assert m["공급 신호"].notna().all(), "공급 신호가 없는 칸이 있습니다"
    m["지표_차이"] = m["예측 수요"] - m["공급 신호"]
    m["지표_비율"] = m["예측 수요"] / (m["공급 신호"] + 1)
    m["공급 부족량"] = m["지표_차이"].clip(lower=0)
    m["시"] = m[T].dt.hour
    te = m[m["기간"] == "테스트"]
    va = m[m["기간"] == "검증"]
    print(f"공급 신호 정의 {'A 대기' if kind == 'idle' else 'B 도착'}, N = {n_min}분, 예측 수요 = XGBoost 규제 후 (테스트 {len(te):,}행 = 20구역 × 1,488구간)")

    # 누수 점검: 10/1 00:00 시점에 알 수 없는 정보(그 뒤 하차, 그 뒤 다음 승차 시각)를 지워도
    # 10/1 00:00 까지의 공급 신호가 같아야 한다
    t0 = int((TEST[0] - START) / STEP)
    probe = vt[vt["하차 시각"] < TEST[0]].copy()
    probe.loc[probe["다음 승차 시각"] >= TEST[0], ["다음 승차 시각", "다음 승차 구역"]] = [pd.NaT, np.nan]
    sup2, _ = supply_signal(probe, zones, n_min, kind)
    same = np.array_equal(sup[:, :t0 + 1], sup2[:, :t0 + 1])
    print(f"누수 점검: 10/1 00:00 뒤 정보를 지워도 그때까지의 공급 신호가 같은가 → {'통과' if same else '실패'}")

    zs = te.groupby("구역").agg(
        예측_수요_평균=("예측 수요", "mean"), 실제_승차_평균=("실제", "mean"),
        공급_신호_평균=("공급 신호", "mean"), 지표_차이_평균=("지표_차이", "mean"),
        지표_비율_평균=("지표_비율", "mean"), 공급_부족량_평균=("공급 부족량", "mean"),
        부족_구간_비율=("공급 부족량", lambda s: (s > 0).mean()),
        부족량_합계=("공급 부족량", "sum")).reset_index()
    zs["부족량 비중"] = zs["부족량_합계"] / zs["부족량_합계"].sum()
    zs = zs.sort_values("공급_부족량_평균", ascending=False)
    zs["순위_차이"] = zs["지표_차이_평균"].rank(ascending=False).astype(int)
    zs["순위_비율"] = zs["지표_비율_평균"].rank(ascending=False).astype(int)
    print("\n[3] 구역별 테스트 기간 평균 (구간당 건수, 공급 신호는 택시 수)")
    print(table(zs.drop(columns=["부족량_합계"])))

    hr = te.groupby("시").agg(예측_수요=("예측 수요", "mean"), 공급_신호=("공급 신호", "mean"),
                             부족_구간_비율=("공급 부족량", lambda s: (s > 0).mean()),
                             공급_부족량=("공급 부족량", "mean")).reset_index()
    print("\n[4] 시간대별 테스트 기간 평균 (20개 구역)")
    print(table(hr))

    s = te[te[T] == show].sort_values("지표_차이", ascending=False)
    if s.empty:
        print(f"\n보인 구간 {show} 이 테스트 기간에 없습니다")
    else:
        print(f"\n[5] 보인 구간 {show:%Y-%m-%d %H:%M} ({show:%a}) 구역별 값")
        print(table(s[["구역", "예측 수요", "실제", "공급 신호", "지표_차이", "지표_비율", "공급 부족량"]]))

    # 블록 15 오차 큰 구역·시간대 처리 근거 (검증 기간 9월 편향만 사용)
    va = va.assign(편향=va["실제"] - va["예측 수요"])
    rows = [{"묶음": "전체", "검증 편향(실제−예측) 평균": va["편향"].mean()}]
    for z in WATCH:
        rows.append({"묶음": f"구역 {z}", "검증 편향(실제−예측) 평균": va.loc[va["구역"] == z, "편향"].mean()})
    rows.append({"묶음": "15~20시", "검증 편향(실제−예측) 평균": va.loc[va["시"].between(15, 20), "편향"].mean()})
    print("\n[6] 검증 기간(9월) 예측 편향: 양수면 과소 예측 → 공급 부족량이 실제보다 작게 잡힘")
    print(table(pd.DataFrame(rows)))

    cols = ["구역", T, "예측 수요", "실제", "공급 신호", "지표_차이", "지표_비율", "공급 부족량"]
    te[cols].to_parquet(OUT, index=False)
    print(f"\n저장: {OUT.relative_to(ROOT)} ({len(te):,}행)")


def main() -> int:
    ap = argparse.ArgumentParser(description="공급 신호와 수급 불균형 지표")
    ap.add_argument("--profile", action="store_true", help="N 후보별 근거 출력 (9월만)")
    ap.add_argument("--window", type=int, help="공급 신호 시간 범위 N(분): 결정 시각 전 N분 안 하차")
    ap.add_argument("--kind", choices=["idle", "arrivals"], default="idle",
                    help="공급 신호 정의: idle=A 대기 택시, arrivals=B 하차 도착 건수")
    ap.add_argument("--show", default="2026-10-14 18:00", help="구역별 값을 보일 테스트 구간")
    args = ap.parse_args()
    if not args.profile and args.window is None:
        ap.error("--profile 또는 --window N 을 주세요")
    vt = vehicle_trips()
    if args.profile:
        profile(vt)
    if args.window is not None:
        build(vt, args.window, args.kind, pd.Timestamp(args.show))
    return 0


if __name__ == "__main__":
    sys.exit(main())
