"""데이터 카드에 옮겨 적을 사실값을 한 번에 출력한다 (블록 6).

읽는 것
- 포털 메타데이터 https://data.cityofchicago.org/api/views/ajtu-isnz.json
  (이름, 라이선스 표기, 출처 표기, 생성일, 마지막 갱신일, 전체 행 수)
- data/raw/download_log.csv   (받은 날짜, 월별 행 수, 파일 크기, 서버 행 수 대조)
- data/defect_log.csv         (결함별 처리 행 수)
- data/demand_table.csv, data/idle_table.csv (처리 이력의 마지막 단계)

저장하는 것: 없음. 출력 원문을 카드 작성과 README 실행 기록에 쓴다.
실행: python module1_preprocessing/card_facts.py
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
META_URL = "https://data.cityofchicago.org/api/views/ajtu-isnz.json"
COUNT_URL = "https://data.cityofchicago.org/resource/ajtu-isnz.json"


def ts(sec) -> str:
    if not sec:
        return "-"
    return datetime.fromtimestamp(int(sec), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def portal_metadata() -> None:
    print("== 1. 포털 메타데이터 ==")
    headers = {}
    token = os.environ.get("SOCRATA_APP_TOKEN")
    if token:
        headers["X-App-Token"] = token
    try:
        m = requests.get(META_URL, headers=headers, timeout=60).json()
        n = requests.get(COUNT_URL, params={"$select": "count(*) AS n"},
                         headers=headers, timeout=60).json()[0]["n"]
    except Exception as e:  # 네트워크 실패여도 나머지 절은 출력
        print(f"메타데이터를 받지 못함: {e}")
        return
    lic = m.get("license") or {}
    print(f"조회 시각        : {datetime.now().astimezone().isoformat(timespec='seconds')}")
    print(f"이름             : {m.get('name')}")
    print(f"출처 표기        : {m.get('attribution')} ({m.get('attributionLink', '-')})")
    print(f"라이선스 이름    : {lic.get('name', '(표기 없음)')}")
    print(f"라이선스 링크    : {lic.get('termsLink', '(표기 없음)')}")
    print(f"licenseId        : {m.get('licenseId', '(표기 없음)')}")
    print(f"생성일           : {ts(m.get('createdAt'))}")
    print(f"마지막 데이터 갱신: {ts(m.get('rowsUpdatedAt'))}")
    print(f"전체 행 수(서버) : {int(n):,}")
    print(f"열 수            : {len(m.get('columns', []))}")
    print(f"설명 첫 400자    : {(m.get('description') or '').strip()[:400]}")
    print()


def download_log() -> None:
    print("== 2. 받은 데이터 (data/raw/download_log.csv) ==")
    p = DATA / "raw" / "download_log.csv"
    if not p.exists():
        print("파일 없음"); print(); return
    log = pd.read_csv(p)
    log = log[~log["file"].astype(str).str.contains("_sample")]
    log = log.drop_duplicates("month", keep="last").sort_values("month")
    print(log[["month", "downloaded_at", "rows", "server_rows", "match", "bytes"]]
          .to_string(index=False))
    print(f"받은 날짜 범위   : {log['downloaded_at'].min()} ~ {log['downloaded_at'].max()}")
    print(f"합계 행 수       : {log['rows'].sum():,}")
    print(f"합계 크기        : {log['bytes'].sum() / 1e6:,.1f} MB (CSV, {len(log['columns'].iloc[0].split(';'))}개 열)")
    print(f"서버 행 수 일치  : {bool(log['match'].all())}")
    print(f"받은 열          : {log['columns'].iloc[0]}")
    print()


def defects() -> None:
    print("== 3. 결함 처리 (data/defect_log.csv) ==")
    p = DATA / "defect_log.csv"
    if not p.exists():
        print("파일 없음"); print(); return
    d = pd.read_csv(p, encoding="utf-8-sig")
    print(d[["결함", "해당 행 수", "승차 건수 제외", "운영지표 제외"]].to_string(index=False))
    print()


def tables() -> None:
    print("== 4. 최종 표 ==")
    for name in ["demand_table.csv", "idle_table.csv"]:
        p = DATA / name
        if not p.exists():
            print(f"{name}: 파일 없음"); continue
        t = pd.read_csv(p, encoding="utf-8-sig")
        start, end = t["구간 시작 시각"].min(), t["구간 시작 시각"].max()
        print(f"{name}: {len(t):,}행, 구역 {t['구역'].nunique()}개, "
              f"{start} ~ {end}, {p.stat().st_size / 1e6:.1f} MB")
        if "승차 건수" in t:
            print(f"  승차 건수 합계 {t['승차 건수'].sum():,}, 0건 칸 {(t['승차 건수'] == 0).mean():.1%}")
        if "경과시간 수" in t:
            print(f"  경과시간 수 합계 {t['경과시간 수'].sum():,}")
    print()


if __name__ == "__main__":
    portal_metadata()
    download_log()
    defects()
    tables()
    sys.exit(0)
