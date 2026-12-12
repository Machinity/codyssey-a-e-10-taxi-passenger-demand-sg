"""seasonal naive 베이스라인과 XGBoost 예측 모델을 두 예측 대상에 학습한다 (요구 4.1~4.5, 5.1).

입력 (features.py 산출물):
    data/interim/features.parquet   구역 × 30분 구간 한 행, 예측 변수 + 두 예측 대상 + 기간
예측 대상:
    승차 건수            구간당 건수, 모든 행(0건 포함)
    운영지표 평균(분)     하차 후 다음 승차까지 경과시간의 구역·구간 평균(하차 구역·시각 기준).
                         승객 대기시간이 아니다. 관측이 있는 행만 학습·평가한다.
베이스라인: seasonal naive = 1주(336구간) 전 같은 시각의 값.
예측 모델: XGBoost. 이 파일의 기본 설정은 "규제 전" 설정이다(조기 종료 없음, 깊은 트리).
          규제(조기 종료, 깊이 제한) 선택은 블록 9에서 검증 기간으로 한다.

블록 8에서는 학습·검증 기간 오차만 출력한다. 테스트 기간은 학습, 정규화, 규제와
하이퍼파라미터 선택에 쓰지 않으며(제약 2), 설정을 확정한 뒤 --eval-test 로 한 번만 평가한다.

사용 예:
    python module2_prediction/train_forecast.py
    python module2_prediction/train_forecast.py --learning-curve
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "interim" / "features.parquet"
PRED_OUT = ROOT / "data" / "interim" / "predictions.parquet"

T = "구간 시작 시각"
TARGETS = {
    # 이름: (열, 단위, seasonal naive 로 쓸 1주 전 열)
    "승차 건수": ("승차 건수", "구간당 건수", "승차_lag336(1주)"),
    "운영지표": ("운영지표 평균(분)", "분, 하차 후 다음 승차까지 경과시간(차량 운영지표)", "운영_lag336(1주)"),
}
NOT_FEATURES = [T, "승차 건수", "운영지표 평균(분)", "기간"]

# 규제 전 설정: 트리를 깊게 두고 1000번을 모두 돈다(조기 종료 없음).
# reg_lambda=1 은 XGBoost 기본값이라 그대로 둔다. 규제 전략은 블록 9에서 바꾼다.
BEFORE = dict(n_estimators=1000, max_depth=10, learning_rate=0.1, min_child_weight=1,
              subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0)
SEED = 42


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def load() -> tuple[pd.DataFrame, list[str]]:
    if not FEATURES.exists():
        sys.exit(f"입력이 없습니다: {FEATURES.relative_to(ROOT)} (module2_prediction/features.py 먼저 실행)")
    g = pd.read_parquet(FEATURES)
    g = g[g["기간"] != "준비(제외)"].copy()      # 첫 1주는 lag336 이 없어 뺀다
    g["구역"] = g["구역"].astype("category")       # 구역 번호는 크기 의미가 없어 범주로 다룬다
    feats = [c for c in g.columns if c not in NOT_FEATURES]
    return g, feats


def naive_pred(df: pd.DataFrame, y_col: str, lag_col: str, train: pd.DataFrame) -> tuple[pd.Series, int]:
    """1주 전 같은 시각의 값. 운영지표는 1주 전 칸에 하차가 없으면 비어 있으므로
    직전 1일 이동평균 → 학습 기간의 구역 평균 순서로 채운다(모두 예측 시점 전 값)."""
    p = df[lag_col].copy()
    missing = int(p.isna().sum())
    if missing:
        p = p.fillna(df["운영_이동평균48(1일)"])
        zone_mean = train.groupby("구역", observed=True)[y_col].mean()
        p = p.fillna(df["구역"].map(zone_mean).astype(float))
    return p, missing


def fit_xgb(tr: pd.DataFrame, va: pd.DataFrame, feats, y_col, params) -> tuple[xgb.XGBRegressor, float]:
    m = xgb.XGBRegressor(objective="reg:squarederror", tree_method="hist", enable_categorical=True,
                         eval_metric=["rmse", "mae"], random_state=SEED, n_jobs=-1, **params)
    t0 = time.time()
    # eval_set 은 오차를 기록만 한다(조기 종료가 없으므로 학습에 영향 없음).
    m.fit(tr[feats], tr[y_col], eval_set=[(tr[feats], tr[y_col]), (va[feats], va[y_col])], verbose=False)
    return m, time.time() - t0


def table(rows: list[dict]) -> str:
    return pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f")


def run_target(name: str, g: pd.DataFrame, feats: list[str], eval_test: bool) -> pd.DataFrame:
    y_col, unit, lag_col = TARGETS[name]
    d = g[g[y_col].notna()]
    tr, va, te = (d[d["기간"] == k] for k in ["학습", "검증", "테스트"])
    print(f"\n=== 예측 대상: {name} ({unit}) ===")
    print(f"행 수: 학습 {len(tr):,} / 검증 {len(va):,} / 테스트 {len(te):,} "
          f"(대상 값이 있는 행만, 구역 {d['구역'].nunique()}개)")
    print(f"대상 값 분포(학습): 평균 {tr[y_col].mean():.2f}, 중앙값 {tr[y_col].median():.2f}, "
          f"최대 {tr[y_col].max():.1f}, 0 비율 {(tr[y_col] == 0).mean():.1%}")

    m, sec = fit_xgb(tr, va, feats, y_col, BEFORE)
    hist = m.evals_result()
    va_rmse_curve = np.array(hist["validation_1"]["rmse"])
    best = int(va_rmse_curve.argmin())
    print(f"XGBoost 규제 전 설정 {BEFORE}")
    print(f"학습 시간 {sec:.1f}초. 검증 RMSE 가 가장 낮았던 반복 {best + 1}회차 "
          f"({va_rmse_curve[best]:.3f}) → 1000회차 {va_rmse_curve[-1]:.3f}")
    for k in [50, 100, 200, 500, 1000]:
        print(f"  {k:>4}회차: 학습 RMSE {hist['validation_0']['rmse'][k - 1]:.3f}, "
              f"검증 RMSE {hist['validation_1']['rmse'][k - 1]:.3f}")

    parts = [("학습", tr), ("검증", va)] + ([("테스트", te)] if eval_test else [])
    rows, preds = [], []
    for part, df in parts:
        pn, miss = naive_pred(df, y_col, lag_col, tr)
        px = m.predict(df[feats])
        if name == "승차 건수":
            px = np.clip(px, 0, None)      # 건수는 음수가 될 수 없다
        rows.append({"기간": part, "모델": "seasonal naive (베이스라인)",
                     "RMSE": rmse(df[y_col], pn), "MAE": mae(df[y_col], pn)})
        rows.append({"기간": part, "모델": "XGBoost 규제 전 (예측 모델)",
                     "RMSE": rmse(df[y_col], px), "MAE": mae(df[y_col], px)})
        if miss:
            print(f"  {part}: 1주 전 값이 없는 {miss:,}행({miss / len(df):.1%})은 직전 1일 평균 → 학습 구역 평균으로 채움")
        preds.append(pd.DataFrame({"예측 대상": name, "기간": part, "구역": df["구역"].astype(int).to_numpy(),
                                   T: df[T].to_numpy(), "실제": df[y_col].to_numpy(),
                                   "seasonal naive": pn.to_numpy(), "XGBoost 규제 전": px}))
    print(f"\n오차 표: {name} ({unit})")
    print(table(rows))

    imp = pd.Series(m.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    print("\n변수 중요도(gain) 상위 8개:")
    print((imp / imp.sum()).head(8).map(lambda v: f"{v:.1%}").to_string())
    return pd.concat(preds, ignore_index=True)


def learning_curve(g: pd.DataFrame, feats: list[str]) -> None:
    """블록 2에서 6개월을 고른 근거 확인용: 학습 기간 길이(검증 직전 1~4개월)별 검증 오차.
    과적합 영향을 줄이려고 중간 설정(깊이 6, 300회)으로 고정한다."""
    y_col = "승차 건수"
    va = g[g["기간"] == "검증"]
    params = dict(n_estimators=300, max_depth=6, learning_rate=0.1)
    rows = []
    for months, start in [(1, "2026-08-01"), (2, "2026-07-01"), (3, "2026-06-01"), (4, "2026-05-08")]:
        tr = g[(g["기간"] == "학습") & (g[T] >= start)]
        m, sec = fit_xgb(tr, va, feats, y_col, params)
        p = np.clip(m.predict(va[feats]), 0, None)
        rows.append({"학습 기간": f"{start} ~ 08-31 ({months}개월)", "학습 행": len(tr),
                     "검증 RMSE": rmse(va[y_col], p), "검증 MAE": mae(va[y_col], p), "초": round(sec, 1)})
    print("\n학습 곡선: 승차 건수, 검증 기간 9월 (XGBoost 깊이 6, 300회)")
    print(table(rows))


def main() -> int:
    ap = argparse.ArgumentParser(description="seasonal naive 와 XGBoost 학습")
    ap.add_argument("--learning-curve", action="store_true", help="학습 기간 1~4개월별 검증 오차도 출력")
    ap.add_argument("--eval-test", action="store_true",
                    help="테스트 기간도 평가한다. 규제·하이퍼파라미터를 확정한 뒤에만 쓴다")
    args = ap.parse_args()

    g, feats = load()
    print(f"입력: {FEATURES.relative_to(ROOT)} {len(g):,}행 (준비 1주 제외), 예측 변수 {len(feats)}개")
    print(", ".join(feats))
    if not args.eval_test:
        print("테스트 기간(10월)은 이번 실행에서 평가하지 않는다.")

    preds = pd.concat([run_target(n, g, feats, args.eval_test) for n in TARGETS], ignore_index=True)
    if args.learning_curve:
        learning_curve(g, feats)

    PRED_OUT.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(PRED_OUT, index=False)
    print(f"\n저장: {PRED_OUT.relative_to(ROOT)} ({len(preds):,}행)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
