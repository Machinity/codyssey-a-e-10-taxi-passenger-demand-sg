"""Chicago Taxi Trips(ajtu-isnz) 운행 기록을 월 단위로 내려받아 data/raw/ 에 CSV로 저장한다.

- SoQL로 기간과 필요한 열만 골라 받는다($select, $where).
- 한 달을 한 파일로 저장하고, 이미 받은 달은 건너뛴다(중단 후 다시 실행 가능).
- 받은 날짜, 행 수, 파일 크기, 서버 행 수와의 대조 결과를 data/raw/download_log.csv 에 남긴다.

사용 예:
    python module1_preprocessing/download.py --start 2026-05 --end 2026-10
    python module1_preprocessing/download.py --start 2026-05 --end 2026-05 --max-pages 1   # 빠른 시험
"""
import argparse
import csv
import io
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

BASE = "https://data.cityofchicago.org/resource/ajtu-isnz"
COLUMNS = [
    "trip_id",
    "taxi_id",
    "trip_start_timestamp",
    "trip_end_timestamp",
    "trip_seconds",
    "trip_miles",
    "pickup_community_area",
    "dropoff_community_area",
    "fare",
    "payment_type",
]
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
LOG_PATH = RAW_DIR / "download_log.csv"


def month_range(start: str, end: str):
    """'2026-05', '2026-10' -> [(2026,5), ..., (2026,10)]"""
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) <= (ey, em):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def where_clause(y: int, m: int) -> str:
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return (
        f"trip_start_timestamp >= '{y:04d}-{m:02d}-01T00:00:00' "
        f"AND trip_start_timestamp < '{ny:04d}-{nm:02d}-01T00:00:00'"
    )


def get(session: requests.Session, url: str, params: dict, retries: int = 5) -> requests.Response:
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, params=params, timeout=180)
            if r.status_code == 200:
                return r
            print(f"  HTTP {r.status_code}: {r.text[:200]}", file=sys.stderr)
        except requests.RequestException as e:
            print(f"  요청 오류: {e}", file=sys.stderr)
        wait = 5 * attempt
        print(f"  {wait}초 후 재시도 ({attempt}/{retries})", file=sys.stderr)
        time.sleep(wait)
    raise RuntimeError(f"요청 실패: {url} {params}")


def server_count(session, where: str) -> int:
    r = get(session, BASE + ".json", {"$select": "count(*) AS n", "$where": where})
    return int(r.json()[0]["n"])


def download_month(session, y: int, m: int, page_size: int, max_pages: int | None) -> dict:
    where = where_clause(y, m)
    suffix = "_sample" if max_pages else ""  # 시험 실행 파일이 본 실행을 막지 않도록 이름을 나눔
    out = RAW_DIR / f"trips_{y:04d}-{m:02d}{suffix}.csv"
    part = out.with_suffix(".csv.part")
    if out.exists():
        print(f"[{y}-{m:02d}] 이미 있음, 건너뜀: {out.name}")
        return {}

    expected = server_count(session, where)
    print(f"[{y}-{m:02d}] 서버 행 수 {expected:,}")

    rows, page, t0 = 0, 0, time.time()
    with open(part, "w", newline="", encoding="utf-8") as f:
        while True:
            params = {
                "$select": ",".join(COLUMNS),
                "$where": where,
                "$order": ":id",          # 페이지를 넘겨도 순서가 고정되도록
                "$limit": page_size,
                "$offset": page * page_size,
            }
            r = get(session, BASE + ".csv", params)
            df = pd.read_csv(io.StringIO(r.text), dtype=str, keep_default_na=False)
            if df.empty:
                break
            df = df.reindex(columns=COLUMNS)  # 열 순서 고정 (없는 열은 빈 값)
            df.to_csv(f, index=False, header=(page == 0))
            rows += len(df)
            page += 1
            print(f"  page {page}: 누적 {rows:,}행 ({time.time() - t0:.0f}초)")
            if len(df) < page_size or (max_pages and page >= max_pages):
                break

    part.rename(out)
    rec = {
        "downloaded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": "ajtu-isnz",
        "month": f"{y:04d}-{m:02d}",
        "file": out.name,
        "rows": rows,
        "server_rows": expected,
        "match": rows == expected,
        "bytes": out.stat().st_size,
        "seconds": round(time.time() - t0),
        "where": where,
        "columns": ";".join(COLUMNS),
    }
    print(f"[{y}-{m:02d}] 저장 {out.name}: {rows:,}행, {rec['bytes'] / 1e6:.1f} MB, "
          f"서버 행 수와 일치={rec['match']}")
    return rec


def append_log(rec: dict) -> None:
    new = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rec.keys()))
        if new:
            w.writeheader()
        w.writerow(rec)


def main() -> int:
    ap = argparse.ArgumentParser(description="Chicago Taxi Trips 월 단위 다운로드")
    ap.add_argument("--start", default="2026-05", help="시작 월 YYYY-MM (포함)")
    ap.add_argument("--end", default="2026-10", help="끝 월 YYYY-MM (포함)")
    ap.add_argument("--page-size", type=int, default=50000)
    ap.add_argument("--max-pages", type=int, default=None, help="시험용: 달마다 이 페이지 수까지만")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    token = os.environ.get("SOCRATA_APP_TOKEN")
    if token:
        session.headers["X-App-Token"] = token
    else:
        print("경고: SOCRATA_APP_TOKEN 이 없어 토큰 없이 요청합니다(속도 제한 가능).", file=sys.stderr)

    total = 0
    for y, m in month_range(args.start, args.end):
        rec = download_month(session, y, m, args.page_size, args.max_pages)
        if rec:
            total += rec["rows"]
            if not args.max_pages:  # 시험 실행은 로그에 남기지 않음
                append_log(rec)
    print(f"완료: 이번 실행에서 {total:,}행 저장, 로그 {LOG_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
