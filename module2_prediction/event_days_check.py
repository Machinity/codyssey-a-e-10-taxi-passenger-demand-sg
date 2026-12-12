"""행사 허가 기간 중 설치·철거일과 실제 행사일의 승차 건수를 비교한다 (A안/B안 판단 근거).

구역 32(루프, 그랜트 파크)·33(니어 사우스, 솔저 필드·박물관 캠퍼스) 일별 승차 건수를
같은 요일의 '허가가 없는 주' 평균과 비교해 비율로 보여 준다.
입력: data/demand_table.csv
사용 예:
    python module2_prediction/event_days_check.py
"""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "data" / "demand_table.csv", encoding="utf-8-sig", parse_dates=["구간 시작 시각"])
d["날짜"] = d["구간 시작 시각"].dt.normalize()
day = d[d["구역"].isin([32, 33])].pivot_table(index="날짜", columns="구역", values="승차 건수", aggfunc="sum")

# 허가 기간(설치~철거, profile_events.py 출력 기준)
permit = [("Taste", "2026-07-04", "2026-07-13"), ("Lollapalooza", "2026-07-15", "2026-08-09"),
          ("Marathon", "2026-09-24", "2026-10-16")]
mask = pd.Series(False, index=day.index)
for _, s, e in permit:
    mask |= (day.index >= s) & (day.index <= e)
holi = pd.to_datetime(["2026-05-25", "2026-06-19", "2026-07-03", "2026-07-04", "2026-09-07", "2026-10-12"])
base_days = day[~mask & ~day.index.isin(holi)]
base = base_days.groupby(base_days.index.dayofweek).median()   # 요일별 기준(허가·공휴일 없는 날의 중앙값)

for name, s, e in permit:
    part = day.loc[s:e].copy()
    ratio = part / base.loc[part.index.dayofweek].to_numpy()
    out = pd.DataFrame({
        "요일": part.index.day_name().str[:3],
        "32 승차": part[32].astype(int), "32 비율": ratio[32].round(2),
        "33 승차": part[33].astype(int), "33 비율": ratio[33].round(2),
    })
    out.index = out.index.strftime("%m-%d")
    print(f"\n[{name} 허가 기간 {s} ~ {e}] 비율 = 그 날 승차 / 같은 요일 기준 중앙값")
    print(out.to_string())
