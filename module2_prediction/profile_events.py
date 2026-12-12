"""행사 후보(시카고 공원관리청 행사 허가, pk66-w54g)를 내려받아 쓸 수 있는지 살펴본다 (요구 3.4~3.6).

출처: https://data.cityofchicago.org/d/pk66-w54g  (택시 데이터와 같은 포털, 같은 이용 약관)
이 스크립트는 열 구성, 기간, 행사 종류, 위치 정보를 출력만 한다. 변수로 쓸지는 출력을 보고 정한다.

출력: data/raw/park_permits.csv (원시, 저장소에 올리지 않음)
사용 예:
    python module2_prediction/profile_events.py
"""
import io
import os
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "park_permits.csv"
DS = "pk66-w54g"
BASE = "https://data.cityofchicago.org"
HDR = {"X-App-Token": os.environ.get("SOCRATA_APP_TOKEN", "")}


def analyze(df: pd.DataFrame) -> None:
    """기간 안의 행사 종류, 장소, 기간 길이를 본다."""
    df = df.copy()
    df["시작"] = pd.to_datetime(df["reservation_start_date"], errors="coerce")
    df["끝"] = pd.to_datetime(df["reservation_end_date"], errors="coerce")
    print(f"\n날짜 범위: {df['시작'].min()} ~ {df['끝'].max()}, 날짜 변환 실패 {df['시작'].isna().sum()}행")
    print(f"시각 정보가 있는 행(00:00이 아닌 시작): {(df['시작'].dt.time.astype(str) != '00:00:00').mean():.1%}")
    inp = df[(df["끝"] >= "2026-05-01") & (df["시작"] <= "2026-10-31")]
    print(f"2026-05-01~10-31과 겹치는 행: {len(inp):,}")
    print("\n[기간 안 permit_status]")
    print(inp["permit_status"].value_counts().to_string())
    inp = inp[inp["permit_status"].isin(["Approved", "Completed", "Issued"])]
    print(f"\n승인된 행만: {len(inp):,}")
    print("\n[기간 안 event_type 전체]")
    print(inp["event_type"].value_counts().to_string())
    big = inp[inp["event_type"].str.contains("Festival|Performance|Special|Concert|Run|Walk|Promotion|Corporate", case=False, na=False)]
    print(f"\n축제·공연·달리기·기업·홍보 행사로 보이는 행: {len(big):,}")
    print("\n[그 행사들의 장소 상위 40 (park_number, park_facility_name)]")
    print(big.groupby(["park_number", "park_facility_name"]).size().sort_values(ascending=False).head(40).to_string())
    dur = (big["끝"] - big["시작"]).dt.days + 1
    print(f"\n행사 일수 분포: {dur.describe().round(1).to_dict()}")
    print("\n[그 행사들 예시 40행: 날짜, 장소, 종류, 설명]")
    cols = ["시작", "끝", "park_facility_name", "event_type", "event_description"]
    pd.set_option("display.max_colwidth", 60)
    print(big.sort_values("시작")[cols].head(40).to_string(index=False))
    kw = "Lollapalooza|Marathon|Air and Water|Air & Water|Taste|Pride|Jazz|Blues|NASCAR|Grant Park Music|Riot Fest|Pitchfork"
    named = inp[inp["event_description"].str.contains(kw, case=False, na=False)]
    print(f"\n[이름으로 찾은 대형 행사 ({kw})]")
    print(named.sort_values("시작")[cols].to_string(index=False))


def main() -> int:
    if RAW.exists() and "--refresh" not in sys.argv:
        print(f"{RAW.relative_to(ROOT)} 를 다시 씁니다 (새로 받으려면 --refresh)")
        analyze(pd.read_csv(RAW, low_memory=False))
        return 0
    meta = requests.get(f"{BASE}/api/views/{DS}.json", headers=HDR, timeout=60).json()
    print(f"이름: {meta.get('name')}")
    print(f"설명: {(meta.get('description') or '')[:400]}")
    print(f"라이선스: {meta.get('license')}  licenseId: {meta.get('licenseId')}")
    print(f"출처 표기: {meta.get('attribution')}  {meta.get('attributionLink')}")
    upd = meta.get("rowsUpdatedAt")
    print(f"행 갱신 시각: {pd.to_datetime(upd, unit='s') if upd else None}")
    print("\n열 (API 이름 | 표시 이름 | 형식 | 설명):")
    for c in meta.get("columns", []):
        print(f"  {c.get('fieldName')} | {c.get('name')} | {c.get('dataTypeName')} | {(c.get('description') or '')[:100]}")

    r = requests.get(f"{BASE}/resource/{DS}.csv", params={"$limit": 1_000_000}, headers=HDR, timeout=300)
    print(f"\n내려받기 HTTP {r.status_code}, {len(r.content)/1e6:.1f} MB")
    if r.status_code != 200:
        print(r.text[:500])
        return 1
    df = pd.read_csv(io.StringIO(r.text), low_memory=False)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW, index=False)
    print(f"행 수: {len(df):,}, 저장: {RAW.relative_to(ROOT)}")

    print("\n열별 결측 비율과 고유값 수:")
    print(pd.DataFrame({"결측": df.isna().mean().map(lambda v: f'{v:.1%}'), "고유값": df.nunique()}).to_string())

    print("\n고유값 50개 이하 열의 값 분포 (상위 15):")
    for c in df.columns:
        if 1 < df[c].nunique() <= 50:
            print(f"\n[{c}]")
            print(df[c].value_counts(dropna=False).head(15).to_string())

    analyze(df)
    return 0


if __name__ == "__main__":
    sys.exit(main())
