"""수급 불균형 지표로 구역별 기사 인센티브를 정하고 구간당 예산 상한 안에서 배분한다 (요구 7.1~7.5).

입력 (블록 14 산출물):
    data/interim/imbalance.parquet     테스트 기간 구역 × 구간: 예측 수요, 공급 신호, 지표_차이, 공급 부족량
    data/interim/predictions.parquet   --profile 에서 검증 기간(9월) 예측 수요
    data/interim/vehicle_trips.parquet --profile 에서 검증 기간 공급 신호 (imbalance.py 함수 재사용)
    data/raw/trips_*.csv               처음 한 번 구역별 평균 요금을 만들 때만 (학습+검증 5~9월만 사용)

인센티브 함수 (구역 z, 구간 t):
    d   = max(예측 수요 − 공급 신호, 0)                      공급 부족량 (지표 = 차이의 양수 부분)
    d_w = w_z × d                                             w_z: 오차가 큰 구역 가중 (기본 1, --weight 로 바꿈)
    배수 m = min(1 + α × d_w, M)                               지표가 클수록 커지는 함수, 상한 M
    요청액 = (m − 1) × 평균 요금_z × d_w                        부족한 건수만큼 기본 요금에 (m−1) 배를 더 얹어 준다
    구간 요청액 합계가 예산 상한 B 를 넘으면 모든 구역의 (m − 1) 을 같은 비율로 줄여 합계를 B 에 맞춘다
    배분 = 줄인 뒤 요청액 (달러, 센트 아래 버림)            → 순위는 그대로, 합계 <= B
    예측 수요 <= 공급 신호 이면 d = 0 이라 배분 0.

출력:
    data/allocation.csv                     기록_기준값.md 의 6개 열 (구간 시작 시각, 구역, 예측 수요, 공급 신호, 배분, 예산 상한)
    data/interim/allocation_detail.parquet  배수, 요금, 가중 등 (블록 16·17 기사 반응 계산용)

사용 예:
    python module3_incentive/allocate.py --profile --alpha 0.01 --mult-cap 1.5 --weight 76=0 56=0   # 검증 기간(9월)으로 α, M, B 후보 근거 (테스트 미사용)
    python module3_incentive/allocate.py --alpha 0.01 --mult-cap 1.5 --budget 2000 --weight 76=0.5
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "module3_incentive"))
sys.path.insert(0, str(ROOT / "module1_preprocessing"))
import imbalance as im  # noqa: E402  (블록 14 공급 신호 함수 재사용)

INTERIM = ROOT / "data" / "interim"
IMB = INTERIM / "imbalance.parquet"
FARE = INTERIM / "fare_by_zone.csv"
OUT = ROOT / "data" / "allocation.csv"
DETAIL = INTERIM / "allocation_detail.parquet"
T = im.T
COLS = ["구간 시작 시각", "구역", "예측 수요", "공급 신호", "배분", "예산 상한"]
WATCH = [76, 56]                       # 블록 14 2.4: 공급 신호가 공항 대기열을 놓치는 구역
PEAK = range(15, 21)                   # 블록 12: 오차가 큰 시간대 15~20시


def table(df: pd.DataFrame) -> str:
    return im.table(df)


def fare_by_zone() -> pd.DataFrame:
    """구역별 평균 요금(승차 구역, 5~9월 학습+검증 기간만). 처음 한 번 원시에서 만들어 저장."""
    if FARE.exists():
        return pd.read_csv(FARE)
    print("fare_by_zone.csv 가 없어 원시 운행 기록에서 만든다 (처음 한 번, 몇 분 걸림)")
    df = im.load_raw()
    s = df["trip_start_timestamp"]
    ok = (s >= im.START) & (s < im.TEST[0]) & df["fare"].between(0.01, 500) & df["pickup_community_area"].notna()
    f = (df.loc[ok].groupby("pickup_community_area")["fare"]
         .agg(평균_요금="mean", 중앙값_요금="median", 건수="size").reset_index()
         .rename(columns={"pickup_community_area": "구역"}))
    f["구역"] = f["구역"].astype(int)
    FARE.parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(FARE, index=False)
    return f


def parse_weight(items: list[str]) -> dict[int, float]:
    w = {}
    for it in items or []:
        z, v = it.split("=")
        w[int(z)] = float(v)
    return w


def allocate(df: pd.DataFrame, alpha: float, mult_cap: float, budget: float,
             weight: dict[int, float]) -> pd.DataFrame:
    """df: 구역, 구간 시작 시각, 예측 수요, 공급 신호, 평균_요금 → 배수·요청액·배분 열 추가."""
    df = df.copy()
    df["공급 부족량"] = (df["예측 수요"] - df["공급 신호"]).clip(lower=0)
    df["가중"] = df["구역"].map(weight).fillna(1.0)
    df["가중 부족량"] = df["가중"] * df["공급 부족량"]
    df["요청 배수"] = np.minimum(1 + alpha * df["가중 부족량"], mult_cap)
    df["요청액"] = (df["요청 배수"] - 1) * df["평균_요금"] * df["가중 부족량"]
    tot = df.groupby(T)["요청액"].transform("sum")
    scale = np.where(tot > budget, budget / tot.where(tot > 0, 1), 1.0)
    df["축소 비율"] = scale
    df["배수"] = 1 + (df["요청 배수"] - 1) * scale
    df["배분"] = np.floor(df["요청액"] * scale * 100) / 100       # 센트 아래 버림 → 합계 <= B
    df["예산 상한"] = float(budget)
    return df


def check(df: pd.DataFrame, n_zones: int, n_slots: int) -> bool:
    s = df.groupby(T)["배분"].sum()
    cap = df.groupby(T)["예산 상한"].first()
    rules = {
        f"행 수 = {n_zones}구역 × {n_slots:,}구간 = {n_zones * n_slots:,}": len(df) == n_zones * n_slots,
        "구간·구역 중복 없음": not df.duplicated([T, "구역"]).any(),
        "열 이름과 순서가 기록_기준값.md 와 같음": list(df[COLS].columns) == COLS,
        "결측 없음": not df[COLS].isna().any().any(),
        "배분 >= 0": bool((df["배분"] >= 0).all()),
        "구간마다 배분 합계 <= 예산 상한": bool((s <= cap + 1e-9).all()),
        "예측 수요 <= 공급 신호 인 칸은 배분 0": bool((df.loc[df["예측 수요"] <= df["공급 신호"], "배분"] == 0).all()),
    }
    print("\n[규칙 점검]")
    for k, v in rules.items():
        print(f"- {k}: {'통과' if v else '실패'}")
    return all(rules.values())


def profile(fare: pd.DataFrame, alpha: float = 0.01, mult_cap: float = 1.5,
            weight: dict[int, float] | None = None) -> None:
    """검증 기간(9월) 예측 수요와 공급 신호로 α, M, B 후보별 요청액 분포. 테스트 기간은 읽지 않는다."""
    vt = im.vehicle_trips()
    _, zones = im.load_demand()
    p = pd.read_parquet(im.PRED)
    p = p[(p["예측 대상"] == "승차 건수") & (p["기간"] == "검증")].copy()
    p["구역"] = p["구역"].astype(int)
    p["예측 수요"] = p["XGBoost 규제 후"].clip(lower=0)
    sup, _ = im.supply_signal(vt, zones, 30, "idle")
    g = im.grid(zones, sup, "공급 신호")
    v = p.merge(g, on=["구역", T], how="left", validate="1:1").merge(fare[["구역", "평균_요금"]], on="구역")
    n_slots = v[T].nunique()
    print(f"검증 기간 {v[T].min():%Y-%m-%d} ~ {v[T].max():%Y-%m-%d}, {len(v):,}행 ({len(zones)}구역 × {n_slots:,}구간), 공급 신호 A 대기 N=30")

    print("\n[1] 구역별 평균 요금 (5~9월 승차 기준, 달러)")
    print(table(fare[fare["구역"].isin(zones)].sort_values("평균_요금", ascending=False)))

    v["공급 부족량"] = (v["예측 수요"] - v["공급 신호"]).clip(lower=0)
    tot = v.groupby(T)["공급 부족량"].sum()
    print("\n[2] 구간당 공급 부족량 합계 (20개 구역, 건) 분포")
    print(table(tot.describe(percentiles=[.1, .25, .5, .75, .9, .95]).rename("부족량 합계").reset_index()))

    rows = []
    for w76 in [1.0, 0.5, 0.0]:
        for a in [0.005, 0.01, 0.02]:
            for m in [1.3, 1.5, 2.0]:
                x = allocate(v, a, m, np.inf, {76: w76, 56: w76})
                c = x.groupby(T)["요청액"].sum()
                sh = x.loc[x["구역"] == 76, "요청액"].sum() / max(x["요청액"].sum(), 1e-9)
                pk = x.loc[x[T].dt.hour.isin(PEAK), "요청액"].sum() / max(x["요청액"].sum(), 1e-9)
                at_cap = (x.loc[x["공급 부족량"] > 0, "요청 배수"] >= m - 1e-9).mean()
                rows.append({"76·56 가중": w76, "α": a, "배수 상한 M": m,
                             "요청액 평균": c.mean(), "중앙값": c.median(), "90%": c.quantile(.9),
                             "최대": c.max(), "76 비중": sh, "15~20시 비중": pk, "상한 닿은 부족 칸": at_cap})
    print("\n[3] 예산 제한 없을 때 구간당 요청액 합계 (달러, 검증 기간) — B 후보를 고르는 근거")
    print(table(pd.DataFrame(rows)))

    weight = weight or {}
    wtxt = ", ".join(f"{z}={v}" for z, v in weight.items()) or "모두 1"
    print(f"\n[4] B 후보별: B 가 요청액보다 작아 줄인 구간 비율과 평균 축소 비율 (α={alpha}, M={mult_cap}, 가중 {wtxt})")
    x = allocate(v, alpha, mult_cap, np.inf, weight)
    c = x.groupby(T)["요청액"].sum()
    rows = []
    for b in [250, 500, 750, 1000, 1500, 2000, 3000, 5000]:
        r = np.minimum(1, b / c.where(c > 0, np.nan)).fillna(1)
        rows.append({"B(달러/구간)": b, "하루 합계": b * 48, "줄인 구간 비율": (c > b).mean(),
                     "평균 축소 비율": r.mean(), "평균 지급액": np.minimum(c, b).mean(),
                     "요청액 대비 지급 비율": np.minimum(c, b).sum() / c.sum()})
    print(table(pd.DataFrame(rows)))
    hr = c.groupby(c.index.hour).mean()
    print("\n[5] 시간대별 구간당 요청액 합계 평균 (같은 설정, 예산 제한 없음)")
    print(table(hr.rename("요청액 평균").rename_axis("시").reset_index()))


def build(fare: pd.DataFrame, alpha: float, mult_cap: float, budget: float,
          weight: dict[int, float], show: pd.Timestamp) -> int:
    if not im.OUT.exists():
        sys.exit(f"{im.OUT.relative_to(ROOT)} 가 없습니다. imbalance.py --window 30 을 먼저 실행하세요.")
    d = pd.read_parquet(im.OUT)
    d["구역"] = d["구역"].astype(int)
    # CSV 에 쓰는 자릿수로 먼저 맞춘다 (반올림 뒤 '예측 수요 <= 공급 신호 → 배분 0' 규칙이 깨지지 않게)
    d["예측 수요"] = d["예측 수요"].round(3)
    d["공급 신호"] = d["공급 신호"].round(0)
    d = d.merge(fare[["구역", "평균_요금"]], on="구역", how="left", validate="m:1")
    assert d["평균_요금"].notna().all(), "평균 요금이 없는 구역이 있습니다"
    n_zones, n_slots = d["구역"].nunique(), d[T].nunique()
    wtxt = ", ".join(f"{z}={v}" for z, v in weight.items()) or "없음(모두 1)"
    print(f"테스트 기간 {d[T].min():%Y-%m-%d} ~ {d[T].max():%Y-%m-%d}, {n_zones}구역 × {n_slots:,}구간")
    print(f"함수: 배수 = min(1 + {alpha} × 가중 × 공급 부족량, {mult_cap}), 배분 = (배수−1) × 구역 평균 요금 × 가중 × 공급 부족량")
    print(f"예산 상한 B = {budget:,.0f} 달러/구간 (하루 {budget * 48:,.0f} 달러), 구역 가중: {wtxt}")

    x = allocate(d, alpha, mult_cap, budget, weight)
    ok = check(x, n_zones, n_slots)

    s = x.groupby(T).agg(배분_합계=("배분", "sum"), 축소_비율=("축소 비율", "first"))
    print("\n[1] 구간별 배분 합계 (달러)")
    print(f"- 평균 {s['배분_합계'].mean():,.2f}, 중앙값 {s['배분_합계'].median():,.2f}, 최대 {s['배분_합계'].max():,.2f}")
    print(f"- 상한에 닿아 줄인 구간 {(s['축소_비율'] < 1).mean():.3f}, 배분이 0인 구간 {(s['배분_합계'] == 0).mean():.3f}")
    print(f"- 기간 합계 {x['배분'].sum():,.2f} (상한 합계 {budget * n_slots:,.0f})")

    zs = x.groupby("구역").agg(
        예측_수요=("예측 수요", "mean"), 공급_신호=("공급 신호", "mean"), 공급_부족량=("공급 부족량", "mean"),
        가중=("가중", "first"), 평균_요금=("평균_요금", "first"), 배수_평균=("배수", "mean"),
        배분_평균=("배분", "mean"), 배분_구간_비율=("배분", lambda v: (v > 0).mean()),
        배분_합계=("배분", "sum")).reset_index()
    zs["배분 비중"] = zs["배분_합계"] / zs["배분_합계"].sum()
    zs["부족량 비중"] = x.groupby("구역")["공급 부족량"].sum().reindex(zs["구역"]).to_numpy() / x["공급 부족량"].sum()
    zs = zs.sort_values("배분_평균", ascending=False).drop(columns=["배분_합계"])
    print("\n[2] 구역별 테스트 기간 평균 (구간당, 배분은 달러)")
    print(table(zs))

    hr = x.assign(시=x[T].dt.hour).groupby("시").agg(
        공급_부족량=("공급 부족량", "sum"), 배분=("배분", "sum")).reset_index()
    hr["부족량 비중"] = hr["공급_부족량"] / hr["공급_부족량"].sum()
    hr["배분 비중"] = hr["배분"] / hr["배분"].sum()
    hr["구간당 배분 합계"] = hr["배분"] / (n_slots / 24)
    print("\n[3] 시간대별 부족량과 배분 비중 (15~20시가 오차 큰 시간대)")
    print(table(hr[["시", "부족량 비중", "배분 비중", "구간당 배분 합계"]]))

    sh = x[x[T] == show].sort_values("배분", ascending=False)
    if sh.empty:
        print(f"\n보인 구간 {show} 이 테스트 기간에 없습니다")
    else:
        print(f"\n[4] 보인 구간 {show:%Y-%m-%d %H:%M} ({show:%a}) 구역별 배분표 (배분 단위 달러, 축소 비율 {sh['축소 비율'].iloc[0]:.3f})")
        print(table(sh[["구역", "예측 수요", "공급 신호", "지표_차이", "공급 부족량", "가중", "요청 배수",
                        "배수", "배분"]]))
        print(f"합계 {sh['배분'].sum():,.2f} / 상한 {budget:,.0f}")

    out = x[COLS].copy()
    out["구간 시작 시각"] = out["구간 시작 시각"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out["예측 수요"] = out["예측 수요"].round(3)
    out["공급 신호"] = out["공급 신호"].round(0).astype(int)
    out = out.sort_values(["구간 시작 시각", "구역"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    # 저장한 파일을 다시 읽어 규칙을 한 번 더 점검 (반올림 뒤에도 성립하는지)
    back = pd.read_csv(OUT, encoding="utf-8-sig", parse_dates=[T])
    ok_file = check(back, n_zones, n_slots)
    x.to_parquet(DETAIL, index=False)
    print(f"\n저장: {OUT.relative_to(ROOT)} ({len(out):,}행, {OUT.stat().st_size / 1e6:.1f} MB), {DETAIL.relative_to(ROOT)}")
    return 0 if (ok and ok_file) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="인센티브 함수와 구간당 예산 배분")
    ap.add_argument("--profile", action="store_true", help="검증 기간(9월)으로 α, M, B 후보 근거 출력")
    ap.add_argument("--alpha", type=float, help="공급 부족 1건당 배수 증가 α")
    ap.add_argument("--mult-cap", type=float, help="인센티브 배수 상한 M")
    ap.add_argument("--budget", type=float, help="구간당 예산 상한 B (달러)")
    ap.add_argument("--weight", nargs="*", default=[], help="구역 가중, 예: 76=0.5 56=0.5 (기본 모두 1)")
    ap.add_argument("--show", default="2026-10-14 18:00", help="배분표를 보일 테스트 구간")
    a = ap.parse_args()
    fare = fare_by_zone()
    if a.profile:
        profile(fare, a.alpha or 0.01, a.mult_cap or 1.5, parse_weight(a.weight))
        return 0
    if None in (a.alpha, a.mult_cap, a.budget):
        ap.error("--profile 또는 --alpha, --mult-cap, --budget 을 모두 주세요")
    return build(fare, a.alpha, a.mult_cap, a.budget, parse_weight(a.weight), pd.Timestamp(a.show))


if __name__ == "__main__":
    sys.exit(main())
