"""시카고 시간별 날씨를 Open-Meteo Historical Weather API에서 받아 저장한다 (요구 3.4, 3.5).

출처: https://open-meteo.com/en/docs/historical-weather-api
이용 조건: https://open-meteo.com/en/licence (API 데이터는 CC BY 4.0, 출처 표기 필요)
API 키가 필요 없다. 요청은 한 번(6개월 × 1지점)이다.

- 지점: 시카고 도심(루프) 한 곳. 상위 20개 구역이 날씨 격자(약 9~25 km) 몇 칸 안에 들어가므로
  모든 구역에 같은 값을 붙인다(구역별 차이는 반영하지 못함, 한계로 기록).
- 시각: timezone=America/Chicago 로 받아 운행 기록(시카고 현지 시각)과 맞춘다.
- 강수량·강설량은 표시된 시각 직전 1시간의 합계, 기온은 표시된 시각의 순간값이다(문서 설명).

출력: data/weather_hourly.csv  (시각, 기온(°C), 강수량(mm), 강설량(cm), 날씨 코드)
      data/weather_download_log.csv  (받은 시각, URL, 행 수)

사용 예:
    python module2_prediction/fetch_weather.py
"""
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "weather_hourly.csv"
LOG = ROOT / "data" / "weather_download_log.csv"

URL = "https://archive-api.open-meteo.com/v1/archive"
PARAMS = {
    "latitude": 41.8837,          # 시카고 루프(구역 32) 부근
    "longitude": -87.6325,
    "start_date": "2026-05-01",
    "end_date": "2026-10-31",
    "hourly": "temperature_2m,precipitation,snowfall,weather_code",
    "timezone": "America/Chicago",
}
RENAME = {
    "time": "시각",
    "temperature_2m": "기온(°C)",
    "precipitation": "강수량(mm)",
    "snowfall": "강설량(cm)",
    "weather_code": "날씨 코드",
}


def main() -> int:
    r = requests.get(URL, params=PARAMS, timeout=60)
    print(f"요청: {r.url}")
    print(f"HTTP 상태: {r.status_code}")
    if r.status_code != 200:
        print(r.text[:500])
        return 1
    js = r.json()
    print(f"응답 지점: 위도 {js.get('latitude')}, 경도 {js.get('longitude')}, 고도 {js.get('elevation')} m, "
          f"시간대 {js.get('timezone')} ({js.get('timezone_abbreviation')})")
    print(f"단위: {js.get('hourly_units')}")

    df = pd.DataFrame(js["hourly"]).rename(columns=RENAME)
    df["시각"] = pd.to_datetime(df["시각"])

    # 점검: 기간, 행 수, 중복, 결측
    expected = pd.date_range("2026-05-01 00:00", "2026-10-31 23:00", freq="h")
    print(f"\n행 수: {len(df):,} (기대 {len(expected):,}, 서머타임 기간이라 시간대 전환 없음)")
    print(f"기간: {df['시각'].min()} ~ {df['시각'].max()}")
    print(f"중복 시각: {df['시각'].duplicated().sum()}")
    print(f"빠진 시각: {len(expected.difference(df['시각']))}")
    print("열별 결측:")
    print(df.isna().sum().to_string())

    print("\n값 분포:")
    print(df.drop(columns="시각").describe().round(2).to_string())
    wet = (df["강수량(mm)"] > 0).mean()
    print(f"\n강수 있는 시간 비율: {wet:.1%}, 1 mm 이상: {(df['강수량(mm)'] >= 1).mean():.1%}")
    print(f"강설 있는 시간 수: {(df['강설량(cm)'] > 0).sum()}")

    df["시각"] = df["시각"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    log = pd.DataFrame([{
        "받은 시각": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "URL": r.url,
        "행 수": len(df),
    }])
    log.to_csv(LOG, index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT.relative_to(ROOT)} ({OUT.stat().st_size/1024:.0f} KB), {LOG.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
