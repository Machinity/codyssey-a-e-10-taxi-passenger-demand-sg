"""seasonal naive 베이스라인과 XGBoost 예측 모델을 두 예측 대상에 학습한다 (요구 4.1~4.6, 5.1).

입력 (features.py 산출물):
    data/interim/features.parquet   구역 × 30분 구간 한 행, 예측 변수 + 두 예측 대상 + 기간
예측 대상:
    승차 건수            구간당 건수, 모든 행(0건 포함)
    운영지표 평균(분)     하차 후 다음 승차까지 경과시간의 구역·구간 평균(하차 구역·시각 기준).
                         승객 대기시간이 아니다. 관측이 있는 행만 학습·평가한다.
베이스라인: seasonal naive = 1주(336구간) 전 같은 시각의 값.
예측 모델: XGBoost.
    규제 전  = 깊이 10, 1000회, 조기 종료 없음 (블록 8)
    규제 후  = --tune 이 검증 기간(9월) RMSE 로 고른 설정 (module2_prediction/xgb_params.json)

테스트 기간(10월)은 학습, 정규화, 규제와 하이퍼파라미터 선택에 쓰지 않는다(제약 2).
--tune 은 학습·검증 기간만 읽는다. 설정을 확정한 뒤 --eval-test 로 테스트를 한 번만 평가한다.
테스트 예측의 시차 변수와 이동평균은 features.py 에서 예측 구간보다 앞선 관측값만으로 만들어졌다.

사용 예:
    python module2_prediction/train_forecast.py --tune         # 규제 탐색, xgb_params.json 저장
    python module2_prediction/train_forecast.py                # 규제 전/후 학습·검증 오차
    python module2_prediction/train_forecast.py --eval-test    # 테스트 기간 평가(한 번만)
"""
import argparse
import itertools
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "interim" / "features.parquet"
PRED_OUT = ROOT / "data" / "interim" / "predictions.parquet"
PARAMS_FILE = ROOT / "module2_prediction" / "xgb_params.json"

T = "구간 시작 시각"
TARGETS = {
    # 이름: (열, 단위, seasonal naive 로 쓸 1주 전 열)
    "승차 건수": ("승차 건수", "구간당 건수", "승차_lag336(1주)"),
    "운영지표": ("운영지표 평균(분)", "분, 하차 후 다음 승차까지 경과시간(차량 운영지표)", "운영_lag336(1주)"),
}
NOT_FEATURES = [T, "승차 건수", "운영지표 평균(분)", "기간"]

# 규제 전 설정 (블록 8): 트리를 깊게 두고 1000번을 모두 돈다(조기 종료 없음).
BEFORE = dict(n_estimators=1000, max_depth=10, learning_rate=0.1, min_child_weight=1,
              subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0)

# 규제 탐색 범위 (블록 9). 학습률은 규제 전과 같은 0.1로 고정해 규제 효과만 비교한다.
ES_ROUNDS = 50                     # 검증 RMSE 가 50회 연속 나아지지 않으면 멈춘다
MAX_ROUNDS = 1000
GRID = dict(max_depth=[3, 4, 6, 8, 10],          # 트리 깊이 제한
            min_child_weight=[1, 20],             # 잎 하나에 필요한 최소 가중치(작은 칸 분할 억제)
            reg_lambda=[1.0, 10.0])               # 잎 값 L2 규제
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


def split(g: pd.DataFrame, y_col: str):
    d = g[g[y_col].notna()]
    return d, *(d[d["기간"] == k] for k in ["학습", "검증", "테스트"])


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


def fit_xgb(tr, va, feats, y_col, params, early_stop: bool = False):
    """eval_set 의 마지막(검증)과 eval_metric 의 마지막(rmse)이 조기 종료 기준이 된다."""
    m = xgb.XGBRegressor(objective="reg:squarederror", tree_method="hist", enable_categorical=True,
                         eval_metric=["mae", "rmse"], random_state=SEED, n_jobs=-1,
                         early_stopping_rounds=ES_ROUNDS if early_stop else None, **params)
    t0 = time.time()
    m.fit(tr[feats], tr[y_col], eval_set=[(tr[feats], tr[y_col]), (va[feats], va[y_col])], verbose=False)
    return m, time.time() - t0


def predict(m, df, feats, name):
    p = m.predict(df[feats])                 # 조기 종료한 모델은 best_iteration 까지만 쓴다
    return np.clip(p, 0, None) if name == "승차 건수" else p   # 건수는 음수가 될 수 없다


def table(rows: list[dict]) -> str:
    return pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f")


# ---------------------------------------------------------------- 규제 탐색 (검증 기간만 사용)
def tune_target(name: str, g: pd.DataFrame, feats: list[str]) -> dict:
    y_col, unit, _ = TARGETS[name]
    _, tr, va, _ = split(g, y_col)           # 테스트 부분은 받지 않는다
    print(f"\n=== 규제 탐색: {name} ({unit}), 학습 {len(tr):,}행 / 검증 {len(va):,}행 ===")
    rows = []

    def record(strategy, params, m, sec, es):
        n_used = (m.best_iteration + 1) if es else params["n_estimators"]
        r = {"전략": strategy, "max_depth": params["max_depth"],
             "min_child_weight": params["min_child_weight"], "reg_lambda": params["reg_lambda"],
             "반복 수": n_used,
             "학습 RMSE": rmse(tr[y_col], predict(m, tr, feats, name)),
             "검증 RMSE": rmse(va[y_col], predict(m, va, feats, name)),
             "검증 MAE": mae(va[y_col], predict(m, va, feats, name)), "초": round(sec, 1)}
        rows.append(r)
        print(f"  {strategy:<16} depth {r['max_depth']:>2} mcw {r['min_child_weight']:>2} "
              f"lambda {r['reg_lambda']:>4} 반복 {n_used:>4}  학습 {r['학습 RMSE']:.3f}  "
              f"검증 {r['검증 RMSE']:.3f} / {r['검증 MAE']:.3f}  ({sec:.0f}초)", flush=True)
        return r

    m, sec = fit_xgb(tr, va, feats, y_col, BEFORE)
    before = record("규제 전", BEFORE, m, sec, es=False)

    es_only = dict(BEFORE, n_estimators=MAX_ROUNDS)
    m, sec = fit_xgb(tr, va, feats, y_col, es_only, early_stop=True)
    record("조기 종료만", es_only, m, sec, es=True)

    m, sec = fit_xgb(tr, va, feats, y_col, dict(BEFORE, max_depth=6))
    record("깊이 제한만(6)", dict(BEFORE, max_depth=6), m, sec, es=False)

    for d, w, lam in itertools.product(*GRID.values()):
        p = dict(BEFORE, n_estimators=MAX_ROUNDS, max_depth=d, min_child_weight=w, reg_lambda=lam)
        m, sec = fit_xgb(tr, va, feats, y_col, p, early_stop=True)
        record("조기 종료+탐색", p, m, sec, es=True)

    res = pd.DataFrame(rows)
    grid = res[res["전략"] == "조기 종료+탐색"]
    best = grid.loc[grid["검증 RMSE"].idxmin()]
    print(f"\n규제 탐색 결과 표: {name} ({unit}), 검증 기간 9월, 학습률 0.1, 조기 종료 {ES_ROUNDS}회")
    print(res.to_markdown(index=False, floatfmt=".3f"))

    print(f"\n규제 전후 검증 오차: {name} ({unit})")
    print(table([
        {"설정": "규제 전 (깊이 10, 1000회, 조기 종료 없음)", "학습 RMSE": before["학습 RMSE"],
         "검증 RMSE": before["검증 RMSE"], "검증 MAE": before["검증 MAE"]},
        {"설정": f"규제 후 (깊이 {best['max_depth']}, min_child_weight {best['min_child_weight']}, "
               f"reg_lambda {best['reg_lambda']}, 조기 종료 → {best['반복 수']}회)",
         "학습 RMSE": best["학습 RMSE"], "검증 RMSE": best["검증 RMSE"], "검증 MAE": best["검증 MAE"]},
    ]))
    return dict(BEFORE, n_estimators=int(best["반복 수"]), max_depth=int(best["max_depth"]),
                min_child_weight=int(best["min_child_weight"]), reg_lambda=float(best["reg_lambda"]))


def tune(g, feats) -> None:
    chosen = {n: tune_target(n, g, feats) for n in TARGETS}
    out = {"선택 기준": "검증 기간(2026-09) RMSE 최소, 조기 종료 반복 수를 n_estimators 로 고정",
           "만든 시각": datetime.now().isoformat(timespec="seconds"), "설정": chosen}
    PARAMS_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {PARAMS_FILE.relative_to(ROOT)}")
    print(json.dumps(chosen, ensure_ascii=False))


# ---------------------------------------------------------------- 최종 학습과 평가
def run_target(name: str, g: pd.DataFrame, feats: list[str], after: dict, eval_test: bool) -> pd.DataFrame:
    y_col, unit, lag_col = TARGETS[name]
    d, tr, va, te = split(g, y_col)
    print(f"\n=== 예측 대상: {name} ({unit}) ===")
    print(f"행 수: 학습 {len(tr):,} / 검증 {len(va):,} / 테스트 {len(te):,} "
          f"(대상 값이 있는 행만, 구역 {d['구역'].nunique()}개)")

    models = {}
    for label, params in [("XGBoost 규제 전", BEFORE), ("XGBoost 규제 후", after)]:
        # 규제 후는 조기 종료로 정한 반복 수를 고정해 다시 학습한다(검증 값은 기록에만 쓰임).
        m, sec = fit_xgb(tr, va, feats, y_col, params)
        models[label] = m
        print(f"{label}: {params} 학습 {sec:.1f}초")

    parts = [("학습", tr), ("검증", va)] + ([("테스트", te)] if eval_test else [])
    rows, preds = [], []
    for part, df in parts:
        pn, miss = naive_pred(df, y_col, lag_col, tr)
        if miss:
            print(f"  {part}: 1주 전 값이 없는 {miss:,}행({miss / len(df):.1%})은 직전 1일 평균 → 학습 구역 평균으로 채움")
        out = {"예측 대상": name, "기간": part, "구역": df["구역"].astype(int).to_numpy(),
               T: df[T].to_numpy(), "실제": df[y_col].to_numpy(), "seasonal naive": pn.to_numpy()}
        rows.append({"기간": part, "모델": "seasonal naive (베이스라인)",
                     "RMSE": rmse(df[y_col], pn), "MAE": mae(df[y_col], pn)})
        for label, m in models.items():
            px = predict(m, df, feats, name)
            out[label] = px
            rows.append({"기간": part, "모델": f"{label} (예측 모델)", "RMSE": rmse(df[y_col], px),
                         "MAE": mae(df[y_col], px)})
        preds.append(pd.DataFrame(out))
    print(f"\n오차 표: {name} ({unit})")
    print(table(rows))

    if eval_test:
        print(f"\n테스트 기간 오차: {name} ({unit}), {te[T].min()} ~ {te[T].max()}, "
              f"구역 {te['구역'].nunique()}개, {len(te):,}행")
        print(table([r for r in rows if r["기간"] == "테스트" and "규제 전" not in r["모델"]]))

    imp = pd.Series(models["XGBoost 규제 후"].get_booster().get_score(importance_type="gain"))
    imp = imp.sort_values(ascending=False)
    print("\n규제 후 모델 변수 중요도(gain) 상위 8개:")
    print((imp / imp.sum()).head(8).map(lambda v: f"{v:.1%}").to_string())
    return pd.concat(preds, ignore_index=True)


def learning_curve(g: pd.DataFrame, feats: list[str]) -> None:
    """블록 2에서 6개월을 고른 근거 확인용: 학습 기간 길이(검증 직전 1~4개월)별 검증 오차."""
    y_col = "승차 건수"
    va = g[g["기간"] == "검증"]
    params = dict(n_estimators=300, max_depth=6, learning_rate=0.1)
    rows = []
    for months, start in [(1, "2026-08-01"), (2, "2026-07-01"), (3, "2026-06-01"), (4, "2026-05-08")]:
        tr = g[(g["기간"] == "학습") & (g[T] >= start)]
        m, sec = fit_xgb(tr, va, feats, y_col, params)
        p = predict(m, va, feats, y_col)
        rows.append({"학습 기간": f"{start} ~ 08-31 ({months}개월)", "학습 행": len(tr),
                     "검증 RMSE": rmse(va[y_col], p), "검증 MAE": mae(va[y_col], p), "초": round(sec, 1)})
    print("\n학습 곡선: 승차 건수, 검증 기간 9월 (XGBoost 깊이 6, 300회)")
    print(table(rows))


def main() -> int:
    ap = argparse.ArgumentParser(description="seasonal naive 와 XGBoost 학습")
    ap.add_argument("--tune", action="store_true", help="검증 기간으로 규제·하이퍼파라미터를 골라 xgb_params.json 에 저장")
    ap.add_argument("--learning-curve", action="store_true", help="학습 기간 1~4개월별 검증 오차도 출력")
    ap.add_argument("--eval-test", action="store_true",
                    help="테스트 기간도 평가한다. 규제·하이퍼파라미터를 확정한 뒤에만 쓴다")
    args = ap.parse_args()

    g, feats = load()
    print(f"입력: {FEATURES.relative_to(ROOT)} {len(g):,}행 (준비 1주 제외), 예측 변수 {len(feats)}개")
    print(", ".join(feats))

    if args.tune:
        print("규제 탐색은 학습·검증 기간만 쓴다. 테스트 기간(10월)은 읽지 않는다.")
        tune(g, feats)
        return 0

    if not PARAMS_FILE.exists():
        sys.exit(f"{PARAMS_FILE.relative_to(ROOT)} 가 없습니다. 먼저 --tune 으로 규제 설정을 정하세요.")
    saved = json.loads(PARAMS_FILE.read_text(encoding="utf-8"))
    print(f"규제 후 설정: {PARAMS_FILE.relative_to(ROOT)} ({saved['선택 기준']}, {saved['만든 시각']})")
    if not args.eval_test:
        print("테스트 기간(10월)은 이번 실행에서 평가하지 않는다.")

    preds = pd.concat([run_target(n, g, feats, saved["설정"][n], args.eval_test) for n in TARGETS],
                      ignore_index=True)
    if args.learning_curve:
        learning_curve(g, feats)

    PRED_OUT.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(PRED_OUT, index=False)
    print(f"\n저장: {PRED_OUT.relative_to(ROOT)} ({len(preds):,}행)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
