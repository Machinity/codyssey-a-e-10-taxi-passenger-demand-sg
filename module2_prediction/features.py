"""예측 변수를 만들고 시간순으로 학습·검증·테스트 기간을 나눈다 (요구 3.1~3.4, 3.7, 3.8, 제약 2).

입력 (module1 산출물):
    data/demand_table.csv   구역, 구간 시작 시각, 승차 건수 (0건 칸 포함한 전체 격자)
    data/idle_table.csv     구역, 구간 시작 시각, 운영지표 평균(분), 경과시간 수 (관측 있는 칸만)
    data/weather_hourly.csv (선택) fetch_weather.py 출력. --no-weather 면 날씨 변수 없이 만든다.
    data/event_days.csv     (선택) 직접 작성한 행사일 표. --no-events 면 행사 변수 없이 만든다.
출력:
    data/interim/features.parquet   구역 × 구간 한 행, 예측 변수 + 두 예측 대상 + 기간 이름

예측 시점: 구간 시작 시각 t. 예측 대상은 구간 [t, t+30분)의 값 하나(요구 3.8).
모든 변수는 t 이전에 끝난 구간의 관측값과 달력, t 이전 시각의 날씨만 쓴다.

사용 예:
    python module2_prediction/features.py
    python module2_prediction/features.py --no-weather
"""
import argparse
import sys
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEMAND = ROOT / "data" / "demand_table.csv"
IDLE = ROOT / "data" / "idle_table.csv"
WEATHER = ROOT / "data" / "weather_hourly.csv"
EVENTS = ROOT / "data" / "event_days.csv"
AFTER_END = pd.Timedelta("2h")   # 행사가 끝난 뒤 귀가 수요를 볼 시간
OUT = ROOT / "data" / "interim" / "features.parquet"

FREQ = "30min"
PER_DAY = 48            # 30분 구간 하루 48개
PER_WEEK = 48 * 7       # 336개

# 기간 분할 (끝은 포함하지 않음)
SPLITS = [
    ("학습", "2026-05-01 00:00", "2026-09-01 00:00"),
    ("검증", "2026-09-01 00:00", "2026-10-01 00:00"),
    ("테스트", "2026-10-01 00:00", "2026-11-01 00:00"),
]
Y_PICK = "승차 건수"
Y_IDLE = "운영지표 평균(분)"


def load_grid() -> pd.DataFrame:
    d = pd.read_csv(DEMAND, encoding="utf-8-sig", parse_dates=["구간 시작 시각"])
    i = pd.read_csv(IDLE, encoding="utf-8-sig", parse_dates=["구간 시작 시각"])
    zones = sorted(d["구역"].unique())
    times = pd.date_range(d["구간 시작 시각"].min(), d["구간 시작 시각"].max(), freq=FREQ)
    full = pd.MultiIndex.from_product([zones, times], names=["구역", "구간 시작 시각"]).to_frame(index=False)
    g = full.merge(d, on=["구역", "구간 시작 시각"], how="left")
    filled = g[Y_PICK].isna().sum()
    g[Y_PICK] = g[Y_PICK].fillna(0)          # 0건 행을 생략했다면 여기서 0으로 채운다(요구 3.1)
    g = g.merge(i[["구역", "구간 시작 시각", Y_IDLE]], on=["구역", "구간 시작 시각"], how="left")
    print(f"격자: 구역 {len(zones)}개 × 구간 {len(times):,}개 = {len(g):,}행 "
          f"(승차 건수 표 {len(d):,}행, 0으로 새로 채운 칸 {filled:,})")
    print(f"운영지표가 없는 칸: {g[Y_IDLE].isna().sum():,} ({g[Y_IDLE].isna().mean():.1%}), 0으로 채우지 않고 결측으로 둠")
    return g.sort_values(["구역", "구간 시작 시각"]).reset_index(drop=True)


def event_flags(g: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """행사 일정은 미리 공개되므로 예측 시점에 알 수 있다.
    축제_당일: 그 구역에 축제·퍼레이드가 있는 날 하루 전체
    도로통제_당일: 그 구역에 도로 통제 행사·퍼레이드가 있는 날 하루 전체
    행사_종료후2시간: 끝 시각이 확인된 행사가 끝난 뒤 2시간 안의 구간"""
    out = pd.DataFrame(0, index=g.index, columns=["축제_당일", "도로통제_당일", "행사_종료후2시간"])
    t = g["구간 시작 시각"]
    day = t.dt.normalize()
    for _, ev in events.iterrows():
        zones = [int(z) for z in str(ev["구역"]).split(";")]
        in_zone = g["구역"].isin(zones)
        for d in pd.date_range(ev["시작 날짜"], ev["끝 날짜"], freq="D"):
            m = in_zone & (day == d)
            if ev["종류"] in ("축제", "퍼레이드"):
                out.loc[m, "축제_당일"] = 1
            if ev["종류"] in ("도로 통제", "퍼레이드"):
                out.loc[m, "도로통제_당일"] = 1
            if isinstance(ev["끝 시각"], str) and ev["끝 시각"]:
                end = d + pd.Timedelta(ev["끝 시각"] + ":00")
                out.loc[in_zone & (t >= end) & (t < end + AFTER_END), "행사_종료후2시간"] = 1
    return out


def add_features(g: pd.DataFrame, weather: pd.DataFrame | None, events: pd.DataFrame | None = None) -> pd.DataFrame:
    g = g.copy()
    t = g["구간 시작 시각"]
    # 달력 변수: 구간 시작 시각만으로 정해진다
    g["하루 중 구간"] = t.dt.hour * 2 + t.dt.minute // 30
    g["요일"] = t.dt.day_of_week
    g["주말"] = (g["요일"] >= 5).astype(int)
    hol = holidays.US(subdiv="IL", years=sorted(t.dt.year.unique()))
    g["공휴일"] = t.dt.date.map(lambda x: int(x in hol))

    # 시차 변수와 이동 평균: 구역별로 한 칸 이상 밀어서(shift) 만든다
    by = g.groupby("구역", sort=False)
    y = by[Y_PICK]
    for k, name in [(1, "승차_lag1"), (2, "승차_lag2"), (PER_DAY, "승차_lag48(1일)"), (PER_WEEK, "승차_lag336(1주)")]:
        g[name] = y.shift(k)
    g["승차_이동평균3(1.5시간)"] = y.transform(lambda s: s.shift(1).rolling(3).mean())
    g["승차_이동평균48(1일)"] = y.transform(lambda s: s.shift(1).rolling(PER_DAY).mean())

    z = by[Y_IDLE]
    for k, name in [(1, "운영_lag1"), (PER_DAY, "운영_lag48(1일)"), (PER_WEEK, "운영_lag336(1주)")]:
        g[name] = z.shift(k)
    # 결측이 있는 계열이라 관측이 있는 칸만으로 평균(직전 1일 창 안에서)
    g["운영_이동평균48(1일)"] = z.transform(lambda s: s.shift(1).rolling(PER_DAY, min_periods=1).mean())

    if weather is not None:
        w = weather.set_index("시각").sort_index()
        w["강수량_3시간(mm)"] = w["강수량(mm)"].rolling(3, min_periods=1).sum()
        # 구간 시작 t 에서 쓸 수 있는 날씨: 시각 ≤ t 인 가장 늦은 정시 값.
        # 강수량은 그 정시 직전 1시간 합계라 t 이전에 끝난 값이다.
        key = t.dt.floor("h")
        for col, name in [("기온(°C)", "기온_직전정시"), ("강수량(mm)", "강수_직전1시간"),
                          ("강수량_3시간(mm)", "강수_직전3시간")]:
            g[name] = key.map(w[col]).to_numpy()
    if events is not None:
        g = pd.concat([g, event_flags(g, events)], axis=1)
    return g


def assign_split(g: pd.DataFrame) -> pd.DataFrame:
    g["기간"] = None
    for name, s, e in SPLITS:
        m = (g["구간 시작 시각"] >= s) & (g["구간 시작 시각"] < e)
        g.loc[m, "기간"] = name
    return g


def leakage_check(g: pd.DataFrame, weather, events, feat_cols) -> bool:
    """테스트 시작 이후 관측값을 터무니없는 값으로 바꿔 다시 만들었을 때,
    테스트 시작 시각까지의 변수 값이 하나도 바뀌지 않는지 본다. 바뀌면 미래 값이 섞인 것이다."""
    cut = pd.Timestamp(SPLITS[2][1])
    raw = g[["구역", "구간 시작 시각", Y_PICK, Y_IDLE]].copy()
    m = raw["구간 시작 시각"] >= cut
    raw.loc[m, Y_PICK] = 99999
    raw.loc[m, Y_IDLE] = 99999
    w2 = None
    if weather is not None:
        w2 = weather.copy()
        w2.loc[w2["시각"] > cut, ["기온(°C)", "강수량(mm)"]] = 99999
    g2 = add_features(raw, w2, events)
    keep = g["구간 시작 시각"] <= cut
    a = g.loc[keep, feat_cols].reset_index(drop=True)
    b = g2.loc[keep, feat_cols].reset_index(drop=True)
    changed = ~((a == b) | (a.isna() & b.isna()))
    n = int(changed.to_numpy().sum())
    print(f"누수 검사: {cut} 이후 관측값을 99999로 바꾼 뒤 {cut}까지 {keep.sum():,}행 × {len(feat_cols)}개 변수 비교 "
          f"→ 바뀐 칸 {n}개 ({'통과' if n == 0 else '실패'})")
    if n:
        print(changed.sum()[changed.sum() > 0].to_string())
    # 한 구간 뒤 행은 lag1 이 바뀐 값(99999)을 받아야 정상(관측된 직전 구간을 쓰므로)
    nxt = g2.loc[g2["구간 시작 시각"] == cut + pd.Timedelta(FREQ), "승차_lag1"]
    print(f"참고: {cut + pd.Timedelta(FREQ)} 행의 승차_lag1 = {nxt.unique()[:3]} (직전 구간 관측을 쓰므로 99999가 정상)")
    return n == 0


def main() -> int:
    ap = argparse.ArgumentParser(description="예측 변수 생성과 시간순 분할")
    ap.add_argument("--no-weather", action="store_true", help="날씨 변수를 결합하지 않는다")
    ap.add_argument("--no-events", action="store_true", help="행사 변수를 결합하지 않는다")
    args = ap.parse_args()
    for p in [DEMAND, IDLE]:
        if not p.exists():
            sys.exit(f"입력이 없습니다: {p.relative_to(ROOT)} (module1_preprocessing/build_table.py 먼저 실행)")

    weather = None
    if not args.no_weather:
        if not WEATHER.exists():
            sys.exit(f"{WEATHER.relative_to(ROOT)} 가 없습니다. fetch_weather.py 를 먼저 실행하거나 --no-weather 를 붙이세요")
        weather = pd.read_csv(WEATHER, encoding="utf-8-sig", parse_dates=["시각"])

    events = None
    if not args.no_events:
        if not EVENTS.exists():
            sys.exit(f"{EVENTS.relative_to(ROOT)} 가 없습니다. 행사일 표를 넣거나 --no-events 를 붙이세요")
        events = pd.read_csv(EVENTS, encoding="utf-8-sig", dtype={"구역": str, "시작 시각": str, "끝 시각": str})
        print(f"행사일 표: {len(events)}건 ({', '.join(events['행사'])})")

    g = load_grid()
    g = add_features(g, weather, events)
    g = assign_split(g)
    feat_cols = [c for c in g.columns if c not in ["구간 시작 시각", Y_PICK, Y_IDLE, "기간"]]

    t = g["구간 시작 시각"]
    hol = holidays.US(subdiv="IL", years=[2026])
    days = sorted({d for d in t.dt.date.unique() if d in hol})
    print("\n사용 기간 안의 공휴일 (holidays.US, subdiv=IL):")
    for d in days:
        print(f"  {d} {pd.Timestamp(d).day_name()[:3]} {hol.get(d)}")

    print(f"\n예측 변수 {len(feat_cols)}개: {', '.join(feat_cols)}")
    print("\n변수별 결측 비율 (lag336 은 첫 1주가 비어 있음):")
    print(g[feat_cols].isna().mean().map(lambda v: f"{v:.1%}").to_string())

    # 첫 1주(lag336 없음)는 학습에서 뺀다: seasonal naive 와 같은 행으로 비교하기 위해
    warm = g["승차_lag336(1주)"].isna()
    g.loc[warm, "기간"] = "준비(제외)"
    print("\n기간 표:")
    rows = []
    for name in ["준비(제외)"] + [s[0] for s in SPLITS]:
        part = g[g["기간"] == name]
        rows.append({
            "기간": name,
            "시작": part["구간 시작 시각"].min(),
            "끝(마지막 구간 시작)": part["구간 시작 시각"].max(),
            "일수": part["구간 시작 시각"].dt.date.nunique(),
            "행 수": len(part),
            "승차 합계": int(part[Y_PICK].sum()),
            "0건 비율": f"{(part[Y_PICK] == 0).mean():.1%}",
            "운영지표 관측 행": int(part[Y_IDLE].notna().sum()),
            "공휴일 일수": len({d for d in part['구간 시작 시각'].dt.date.unique() if d in hol}),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    print()
    if events is not None:
        print("행사 변수가 1인 행 수와 그 행의 평균 승차 건수 (0인 행 평균과 비교):")
        for c in ["축제_당일", "도로통제_당일", "행사_종료후2시간"]:
            on = g[c] == 1
            print(f"  {c}: {on.sum():,}행, 평균 {g.loc[on, Y_PICK].mean():.1f} (0인 행 {g.loc[~on, Y_PICK].mean():.1f}), "
                  f"기간별 {g.loc[on, '기간'].value_counts().to_dict()}")
        print()
    ok = leakage_check(g, weather, events, feat_cols)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    g.to_parquet(OUT, index=False)
    print(f"\n저장: {OUT.relative_to(ROOT)} ({len(g):,}행, {len(g.columns)}열)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
