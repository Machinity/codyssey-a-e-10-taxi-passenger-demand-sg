"""승차 건수 테스트 기간 오차를 시간대별, 구역별로 나누고 실제 값 대 예측 값 그래프를 저장한다 (요구 5.3, 5.4).

입력 (다시 학습하지 않는다. 이미 저장한 테스트 예측만 읽는다):
    data/interim/predictions.parquet     train_forecast.py --eval-test 산출물 (seasonal naive, XGBoost)
    data/interim/predictions_dl.parquet  train_cnn_lstm.py --eval-test 산출물 (CNN-LSTM, 없으면 빼고 진행)
    data/event_days.csv                  행사 날짜 (오차 큰 날 해석용)
출력:
    표준 출력: 시간대별 오차 표, 구역별 오차 표, 오차 큰 날과 구간 (Markdown 표)
    docs/actual_vs_pred_week.png   구역 8, 76 의 테스트 한 주 실제 값 대 예측 값
    docs/actual_vs_pred_scatter.png  테스트 전체 실제 값 대 XGBoost 예측 값
    docs/error_by_hour.png         시간대별 평균 승차 건수와 모델별 RMSE
    docs/error_by_zone.png         구역별 모델별 RMSE

사용 예:
    python module2_prediction/error_analysis.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "data" / "interim" / "predictions.parquet"
PRED_DL = ROOT / "data" / "interim" / "predictions_dl.parquet"
EVENTS = ROOT / "data" / "event_days.csv"
DOCS = ROOT / "docs"

T = "구간 시작 시각"
TARGET = "승차 건수"
MODELS = {  # 열 이름: (표 이름, 색)
    "seasonal naive": ("seasonal naive", "#f47230"),
    "XGBoost 규제 후": ("XGBoost 규제 후", "#257de0"),
    "CNN-LSTM": ("CNN-LSTM", "#00b894"),
}
ACTUAL_COLOR = "#191919"
ZONE_NAMES = {
    1: "Rogers Park", 2: "West Ridge", 3: "Uptown", 4: "Lincoln Square", 6: "Lake View",
    7: "Lincoln Park", 8: "Near North Side", 22: "Logan Square", 24: "West Town", 28: "Near West Side",
    32: "Loop", 33: "Near South Side", 35: "Douglas", 38: "Grand Boulevard", 39: "Kenwood",
    41: "Hyde Park", 43: "South Shore", 56: "Garfield Ridge", 76: "O'Hare", 77: "Edgewater",
}
WEEK = ("2026-10-05", "2026-10-11")  # 테스트 기간 중 월~일 한 주 (10/11 시카고 마라톤 포함)
WEEK_ZONES = [8, 76]

_FONTS = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in ["AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic",
                                           "Noto Sans CJK KR"] if f in _FONTS] + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def load() -> tuple[pd.DataFrame, list[str]]:
    for p in [PRED]:
        if not p.exists():
            sys.exit(f"입력이 없습니다: {p.relative_to(ROOT)} (train_forecast.py --eval-test 를 먼저 실행)")
    x = pd.read_parquet(PRED)
    x = x[(x["예측 대상"] == TARGET) & (x["기간"] == "테스트")].copy()
    if x.empty:
        sys.exit("predictions.parquet 에 테스트 예측이 없습니다. train_forecast.py --eval-test 로 만든 파일인지 확인하세요.")
    models = ["seasonal naive", "XGBoost 규제 후"]
    if PRED_DL.exists():
        d = pd.read_parquet(PRED_DL)
        d = d[(d["예측 대상"] == TARGET) & (d["기간"] == "테스트")]
        if len(d):
            n0 = len(x)
            x = x.merge(d[["구역", T, "CNN-LSTM"]], on=["구역", T], how="inner")
            if len(x) != n0:
                print(f"주의: CNN-LSTM 과 겹치는 행 {len(x):,} / {n0:,}")
            models.append("CNN-LSTM")
    if "CNN-LSTM" not in models:
        print("CNN-LSTM 테스트 예측이 없어 두 모델만 비교한다 (train_cnn_lstm.py --eval-test 산출물 필요).")
    x[T] = pd.to_datetime(x[T])
    x["구역"] = x["구역"].astype(int)
    x["시간대"] = x[T].dt.hour
    x["날짜"] = x[T].dt.date
    return x.reset_index(drop=True), models


def err_table(x: pd.DataFrame, key: str, models: list[str]) -> pd.DataFrame:
    rows = []
    total_se = ((x["실제"] - x["XGBoost 규제 후"]) ** 2).sum()
    for k, g in x.groupby(key):
        r = {key: k, "행 수": len(g), "평균 실제": g["실제"].mean()}
        for m in models:
            r[f"{MODELS[m][0]} RMSE"] = rmse(g["실제"], g[m])
            r[f"{MODELS[m][0]} MAE"] = mae(g["실제"], g[m])
        r["XGB MAE/평균"] = r["XGBoost 규제 후 MAE"] / r["평균 실제"] if r["평균 실제"] > 0 else np.nan
        r["XGB 제곱오차 비중"] = ((g["실제"] - g["XGBoost 규제 후"]) ** 2).sum() / total_se
        rows.append(r)
    return pd.DataFrame(rows)


def fmt(df: pd.DataFrame) -> str:
    out = df.copy()
    for c in out.columns:
        if c in ("XGB MAE/평균", "XGB 제곱오차 비중"):
            out[c] = out[c].map(lambda v: f"{v:.1%}")
        elif c in ("행 수", "실제 합"):
            out[c] = out[c].map(lambda v: f"{int(round(v)):,}")
        elif out[c].dtype.kind == "f":
            out[c] = out[c].map(lambda v: f"{v:.3f}")
    return out.to_markdown(index=False, disable_numparse=True)


def top_list(s: pd.Series, n: int = 3) -> str:
    return ", ".join(f"{k} ({v:.3f})" for k, v in s.sort_values(ascending=False).head(n).items())


def event_map() -> dict:
    if not EVENTS.exists():
        return {}
    ev = pd.read_csv(EVENTS, encoding="utf-8-sig")
    m = {}
    for _, e in ev.iterrows():
        for d in pd.date_range(e["시작 날짜"], e["끝 날짜"]):
            for z in str(e["구역"]).split(";"):
                m.setdefault((d.date(), int(z)), []).append(e["행사"])
    return m


def plot_week(x: pd.DataFrame, models: list[str]) -> Path:
    w = x[(x[T] >= WEEK[0]) & (x[T] < pd.Timestamp(WEEK[1]) + pd.Timedelta(days=1))]
    fig, axes = plt.subplots(len(WEEK_ZONES), 1, figsize=(12, 3.4 * len(WEEK_ZONES)), sharex=True)
    for ax, z in zip(np.atleast_1d(axes), WEEK_ZONES):
        g = w[w["구역"] == z].sort_values(T)
        ax.plot(g[T], g["실제"], color=ACTUAL_COLOR, lw=2, label="실제")
        for m in ["seasonal naive", "XGBoost 규제 후"]:
            ax.plot(g[T], g[m], color=MODELS[m][1], lw=1.4, alpha=0.9, label=MODELS[m][0])
        ax.set_title(f"구역 {z} {ZONE_NAMES.get(z, '')}: 실제 값 대 예측 값 ({WEEK[0]} ~ {WEEK[1]}, 30분 구간)",
                     loc="left", fontsize=11)
        ax.set_ylabel("승차 건수 (구간당 건수)")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    np.atleast_1d(axes)[0].legend(loc="upper left", ncol=3, frameon=False)
    fig.tight_layout()
    out = DOCS / "actual_vs_pred_week.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_scatter(x: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(x["실제"], x["XGBoost 규제 후"], s=4, alpha=0.25, color=MODELS["XGBoost 규제 후"][1],
               edgecolors="none")
    hi = float(max(x["실제"].max(), x["XGBoost 규제 후"].max())) * 1.03
    ax.plot([0, hi], [0, hi], color="#666666", lw=1, ls="--", label="예측 = 실제")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("실제 승차 건수 (구간당 건수)")
    ax.set_ylabel("XGBoost 규제 후 예측 (구간당 건수)")
    ax.set_title(f"테스트 기간 실제 값 대 예측 값 ({len(x):,}행)", loc="left", fontsize=11)
    ax.legend(loc="upper left", frameon=False)
    ax.grid(color="#e5e5e5", lw=0.8)
    fig.tight_layout()
    out = DOCS / "actual_vs_pred_scatter.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_hour(h: pd.DataFrame, models: list[str]) -> Path:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
    a1.bar(h["시간대"], h["평균 실제"], color="#9c9c9c", width=0.8)
    a1.set_ylabel("평균 승차 건수\n(구간당 건수)")
    a1.set_title("시간대별 평균 승차 건수 (테스트 기간, 20개 구역)", loc="left", fontsize=11)
    for m in models:
        n = MODELS[m][0]
        a2.plot(h["시간대"], h[f"{n} RMSE"], color=MODELS[m][1], lw=2, marker="o", ms=4, label=n)
    a2.set_ylabel("RMSE (구간당 건수)")
    a2.set_xlabel("시간대 (구간 시작 시각의 시, 시카고 현지 시각)")
    a2.set_title("시간대별 RMSE", loc="left", fontsize=11)
    a2.set_xticks(range(0, 24))
    a2.legend(frameon=False, ncol=len(models))
    for a in (a1, a2):
        a.grid(axis="y", color="#e5e5e5", lw=0.8)
    fig.tight_layout()
    out = DOCS / "error_by_hour.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_zone(zt: pd.DataFrame, models: list[str]) -> Path:
    zt = zt.sort_values("XGBoost 규제 후 RMSE")
    y = np.arange(len(zt))
    hgt = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 8))
    for i, m in enumerate(models):
        n = MODELS[m][0]
        ax.barh(y + (i - (len(models) - 1) / 2) * hgt, zt[f"{n} RMSE"], height=hgt * 0.9,
                color=MODELS[m][1], label=n)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{z} {ZONE_NAMES.get(z, '')}" for z in zt["구역"]])
    ax.set_xlabel("RMSE (구간당 건수)")
    ax.set_title("구역별 RMSE (테스트 기간, 30분 구간, XGBoost 오차 순)", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    fig.tight_layout()
    out = DOCS / "error_by_zone.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> int:
    x, models = load()
    DOCS.mkdir(exist_ok=True)
    print(f"입력: 테스트 기간 {x[T].min()} ~ {x[T].max()}, 구역 {x['구역'].nunique()}개, {len(x):,}행, "
          f"모델 {', '.join(models)}")
    print("전체: " + ", ".join(f"{MODELS[m][0]} RMSE {rmse(x['실제'], x[m]):.3f} / MAE {mae(x['실제'], x[m]):.3f}"
                              for m in models))
    print("(전체 값이 블록 9, 10 의 테스트 표와 같으면 같은 예측을 읽은 것이다.)")

    h = err_table(x, "시간대", models)
    print("\n## 시간대별 오차 표 (예측 대상 승차 건수, 구간당 건수; 시간대 = 구간 시작 시각의 시, 30분 구간 2개 × 20개 구역 × 31일)")
    print(fmt(h))
    print(f"\nXGBoost RMSE 큰 시간대: {top_list(h.set_index('시간대')['XGBoost 규제 후 RMSE'])}")
    print(f"XGBoost MAE/평균 큰 시간대(상대 오차): {top_list(h.set_index('시간대')['XGB MAE/평균'])}")

    zt = err_table(x, "구역", models)
    zt.insert(1, "이름", zt["구역"].map(ZONE_NAMES))
    zt = zt.sort_values("XGBoost 규제 후 RMSE", ascending=False)
    print("\n## 구역별 오차 표 (예측 대상 승차 건수, 구간당 건수; XGBoost RMSE 큰 순)")
    print(fmt(zt))
    print(f"\nXGBoost RMSE 큰 구역: {top_list(zt.set_index('구역')['XGBoost 규제 후 RMSE'])}")
    print(f"XGBoost MAE/평균 큰 구역(상대 오차): {top_list(zt.set_index('구역')['XGB MAE/평균'])}")

    # 오차가 큰 날과 구간 (해석용)
    ev = event_map()
    x["XGB 오차"] = x["XGBoost 규제 후"] - x["실제"]
    zd = (x.groupby(["구역", "날짜"])
          .apply(lambda g: pd.Series({"실제 합": g["실제"].sum(), "XGB 예측 합": g["XGBoost 규제 후"].sum(),
                                      "XGB RMSE": rmse(g["실제"], g["XGBoost 규제 후"])}), include_groups=False)
          .reset_index().sort_values("XGB RMSE", ascending=False).head(10))
    zd["요일"] = pd.to_datetime(zd["날짜"]).dt.day_name().str[:3]
    zd["행사"] = [", ".join(ev.get((d, z), [])) for d, z in zip(zd["날짜"], zd["구역"])]
    print("\n## XGBoost 오차가 큰 구역 × 날짜 상위 10")
    print(fmt(zd[["구역", "날짜", "요일", "실제 합", "XGB 예측 합", "XGB RMSE", "행사"]]))

    big = x.reindex(x["XGB 오차"].abs().sort_values(ascending=False).index).head(15)
    big = big.assign(요일=big[T].dt.day_name().str[:3])
    print("\n## XGBoost 절대 오차가 큰 구간 상위 15 (오차 = 예측 - 실제)")
    print(fmt(big[["구역", T, "요일", "실제", "seasonal naive", "XGBoost 규제 후", "XGB 오차"]]))

    wk = x.assign(주말=x[T].dt.day_of_week >= 5).groupby("주말").apply(
        lambda g: pd.Series({"행 수": len(g), "평균 실제": g["실제"].mean(),
                             "XGB RMSE": rmse(g["실제"], g["XGBoost 규제 후"]),
                             "XGB MAE": mae(g["실제"], g["XGBoost 규제 후"])}), include_groups=False).reset_index()
    print("\n## 평일과 주말 (참고)")
    print(fmt(wk))

    print("\n그래프 저장:")
    for f in [plot_week(x, models), plot_scatter(x), plot_hour(h, models), plot_zone(zt, models)]:
        print(f"  {f.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
