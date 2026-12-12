"""이웃 구역과 직전 구간을 함께 입력으로 받는 CNN-LSTM (요구 8.1~8.3).

입력:
    data/interim/features.parquet     features.py 산출물 (기간 분할도 여기서 그대로 읽는다, 요구 8.1)
    data/zone_neighbors.csv           zone_neighbors.py 산출물 (구역마다 자기 자신 + 이웃 K개)
    data/interim/predictions.parquet  train_forecast.py 산출물 (seasonal naive, XGBoost 예측; 세 모델 표용)
출력:
    data/interim/cnn_lstm_<대상>.pt       학습한 가중치와 정규화 통계(학습 기간 값으로만 계산)
    data/interim/predictions_dl.parquet   CNN-LSTM 예측 (학습/검증, --eval-test 면 테스트도)

입력 한 개 = 구역 z, 예측 구간 t:
    시퀀스  (L 구간, K+1 구역, 3 채널)  구간 t-L … t-1, 구역 z 와 이웃 K 개의
            log1p(승차 건수), 운영지표 평균(분)(없으면 0), 운영지표 관측 여부
    보조 입력  구간 t 의 달력·날씨·행사 변수와 구역 z 의 1일·1주 전 값 (features.py 의 변수, 모두 t 전에 알 수 있음)
구조:
    CNN   각 구간마다 Conv1d(1x1) → Conv1d(커널 K+1) 로 이웃 축을 합쳐 공간 특징 32개
    LSTM  L 구간의 공간 특징을 순서대로 읽어 마지막 은닉 상태 64개
    출력  [LSTM 은닉, 보조 입력, 구역 임베딩] → 완전연결 → 구간 t 의 값 하나 (요구 3.8)
규제: 드롭아웃 0.2, 가중치 감쇠 1e-5, 검증 RMSE 기준 조기 종료(8 에폭).
학습률: 1e-3 에서 시작해 검증 RMSE 가 2 에폭 나아지지 않으면 절반으로 줄인다.

테스트 기간(10월)은 학습, 정규화 통계, 조기 종료, 설정 선택에 쓰지 않는다(제약 2).
테스트 예측의 시퀀스는 예측 구간보다 앞선 구간의 관측값만 쓴다.

사용 예:
    python module2_prediction/train_cnn_lstm.py               # 학습·검증, 가중치 저장
    python module2_prediction/train_cnn_lstm.py --eval-test   # 저장한 가중치로 테스트 한 번 평가, 세 모델 표
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "interim" / "features.parquet"
NEIGHBORS = ROOT / "data" / "zone_neighbors.csv"
PRED_XGB = ROOT / "data" / "interim" / "predictions.parquet"
PRED_OUT = ROOT / "data" / "interim" / "predictions_dl.parquet"
MODEL_DIR = ROOT / "data" / "interim"

T = "구간 시작 시각"
TARGETS = {
    "승차 건수": ("승차 건수", "구간당 건수"),
    "운영지표": ("운영지표 평균(분)", "분, 하차 후 다음 승차까지 경과시간(차량 운영지표)"),
}
# 보조 입력으로 쓸 features.py 변수 (있는 것만 쓴다)
EXO_PLAIN = ["주말", "공휴일", "축제_당일", "도로통제_당일", "행사_종료후2시간"]
EXO_SCALE = ["기온_직전정시", "강수_직전1시간", "강수_직전3시간"]
EXO_PICK_LAGS = ["승차_lag48(1일)", "승차_lag336(1주)"]
EXO_IDLE_LAGS = ["운영_lag48(1일)", "운영_lag336(1주)"]

CFG = dict(seq_len=8, cnn_ch=32, hidden=64, emb=4, dropout=0.2, lr=1e-3, weight_decay=1e-5,
           batch=512, max_epochs=60, patience=8, lr_patience=2)
SEED = 42


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


# ---------------------------------------------------------------- 데이터 준비
class Data:
    """구역 × 구간 격자를 배열로 바꾸고, 정규화 통계는 학습 기간 값으로만 계산한다."""

    def __init__(self, g: pd.DataFrame, nb: pd.DataFrame, k: int):
        self.zones = [int(z) for z in sorted(g["구역"].astype(int).unique())]
        zi = {z: i for i, z in enumerate(self.zones)}
        self.times = np.sort(g[T].unique())
        g = g.assign(_z=g["구역"].astype(int).map(zi)).sort_values([T, "_z"])
        nz, nt = len(self.zones), len(self.times)
        if len(g) != nz * nt:
            sys.exit(f"격자가 꽉 차 있지 않다: {len(g)}행 ≠ {nz}×{nt}")
        grid = lambda col: g[col].to_numpy(dtype=float).reshape(nt, nz)   # noqa: E731
        self.pick = grid("승차 건수")
        self.idle = grid("운영지표 평균(분)")
        self.part = g["기간"].to_numpy().reshape(nt, nz)[:, 0]
        train_t = self.part == "학습"

        # 이웃 표 → 구역마다 [자기, 이웃1..K] 의 배열 위치
        nb = nb[nb["순서"] <= k].sort_values(["구역", "순서"])
        self.nb_idx = np.zeros((nz, k + 1), dtype=np.int64)
        for z, sub in nb.groupby("구역"):
            if z not in zi:
                continue
            ids = sub["이웃 구역"].astype(int).tolist()
            if len(ids) != k + 1 or any(o not in zi for o in ids):
                sys.exit(f"이웃 표에 구역 {z} 의 이웃 {k}개가 없다: {ids} (zone_neighbors.py --k {k})")
            self.nb_idx[zi[z]] = [zi[o] for o in ids]

        # 정규화 통계 (학습 기간만)
        lp = np.log1p(self.pick)
        self.s = dict(p_mu=lp[train_t].mean(), p_sd=lp[train_t].std(),
                      i_mu=np.nanmean(self.idle[train_t]), i_sd=np.nanstd(self.idle[train_t]))
        im = ~np.isnan(self.idle)
        self.seq = np.stack([(lp - self.s["p_mu"]) / self.s["p_sd"],
                             np.where(im, (np.nan_to_num(self.idle) - self.s["i_mu"]) / self.s["i_sd"], 0.0),
                             im.astype(float)], axis=-1).astype(np.float32)      # (구간, 구역, 3)

        # 보조 입력 (구간 t, 구역 z 의 행)
        cols, names = [], []
        hod = grid("하루 중 구간")
        cols += [np.sin(2 * np.pi * hod / 48), np.cos(2 * np.pi * hod / 48)]
        names += ["시각 sin", "시각 cos"]
        dow = grid("요일").astype(int)
        for d in range(7):
            cols.append((dow == d).astype(float))
            names.append(f"요일={d}")
        for c in EXO_PLAIN:
            if c in g:
                cols.append(grid(c)); names.append(c)
        for c in EXO_SCALE:
            if c in g:
                v = grid(c)
                mu, sd = np.nanmean(v[train_t]), np.nanstd(v[train_t]) or 1.0
                cols.append(np.nan_to_num((v - mu) / sd)); names.append(c)
        for c in EXO_PICK_LAGS:
            v = (np.log1p(grid(c)) - self.s["p_mu"]) / self.s["p_sd"]
            cols.append(np.nan_to_num(v)); names.append(c)
        for c in EXO_IDLE_LAGS:
            v = grid(c)
            cols.append(np.where(np.isnan(v), 0.0, (v - self.s["i_mu"]) / self.s["i_sd"]))
            cols.append((~np.isnan(v)).astype(float))
            names += [c, c + " 관측 여부"]
        self.exo = np.stack(cols, axis=-1).astype(np.float32)          # (구간, 구역, 보조 변수)
        self.exo_names = names

    def samples(self, y: np.ndarray, part: str, L: int):
        """(구간 위치, 구역 위치) 쌍. 대상 값이 있고 앞에 L 구간이 있는 행만."""
        ti, zi = np.nonzero((self.part == part)[:, None] & ~np.isnan(y))
        keep = ti >= L
        return ti[keep], zi[keep]

    def batch(self, ti, zi, L):
        win = ti[:, None] + np.arange(-L, 0)[None, :]                # t-L … t-1 (t 는 포함하지 않음)
        nbz = self.nb_idx[zi]                                        # (B, K+1)
        x = self.seq[win[:, :, None], nbz[:, None, :]]               # (B, L, K+1, 3)
        return (torch.from_numpy(x), torch.from_numpy(self.exo[ti, zi]),
                torch.from_numpy(zi.astype(np.int64)))


# ---------------------------------------------------------------- 모델
class CNNLSTM(nn.Module):
    def __init__(self, n_zones, k, n_exo, cfg):
        super().__init__()
        c = cfg["cnn_ch"]
        self.cnn = nn.Sequential(nn.Conv1d(3, 16, kernel_size=1), nn.ReLU(),
                                 nn.Conv1d(16, c, kernel_size=k + 1), nn.ReLU())   # 이웃 축을 하나로
        self.lstm = nn.LSTM(c, cfg["hidden"], batch_first=True)
        self.emb = nn.Embedding(n_zones, cfg["emb"])
        self.head = nn.Sequential(nn.Linear(cfg["hidden"] + n_exo + cfg["emb"], 64), nn.ReLU(),
                                  nn.Dropout(cfg["dropout"]), nn.Linear(64, 1))

    def forward(self, x, exo, z):
        b, L, n, ch = x.shape
        f = self.cnn(x.reshape(b * L, n, ch).transpose(1, 2)).reshape(b, L, -1)   # 구간마다 공간 특징
        _, (h, _) = self.lstm(f)
        return self.head(torch.cat([h[-1], exo, self.emb(z)], dim=1)).squeeze(1)


def predict(model, D, ti, zi, y_mu, y_sd, L, clip0):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(ti), 4096):
            x, e, z = D.batch(ti[s:s + 4096], zi[s:s + 4096], L)
            out.append(model(x, e, z).numpy())
    p = np.concatenate(out) * y_sd + y_mu
    return np.clip(p, 0, None) if clip0 else p


def train_target(name, D, k, cfg):
    y_col, unit = TARGETS[name]
    y = D.pick if name == "승차 건수" else D.idle
    L = cfg["seq_len"]
    tr, va = D.samples(y, "학습", L), D.samples(y, "검증", L)
    y_tr, y_va = y[tr], y[va]
    y_mu, y_sd = float(y_tr.mean()), float(y_tr.std())              # 대상 정규화도 학습 기간만
    print(f"\n=== CNN-LSTM 학습: {name} ({unit}) ===")
    print(f"표본: 학습 {len(y_tr):,} / 검증 {len(y_va):,}, 시퀀스 {L}구간({L * 30}분) × 구역 {k + 1}개 × 3채널, "
          f"보조 입력 {D.exo.shape[-1]}개")

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = CNNLSTM(len(D.zones), k, D.exo.shape[-1], cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    # 검증 RMSE 가 2 에폭 연속 나아지지 않으면 학습률을 절반으로 줄인다
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=cfg["lr_patience"])
    lossf = nn.MSELoss()
    yt = torch.from_numpy(((y_tr - y_mu) / y_sd).astype(np.float32))
    best, best_ep, wait, hist = np.inf, 0, 0, []
    for ep in range(1, cfg["max_epochs"] + 1):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(y_tr))
        tot = 0.0
        for s in range(0, len(order), cfg["batch"]):
            idx = order[s:s + cfg["batch"]]
            x, e, z = D.batch(tr[0][idx], tr[1][idx], L)
            opt.zero_grad()
            loss = lossf(model(x, e, z), yt[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        pv = predict(model, D, *va, y_mu, y_sd, L, name == "승차 건수")
        v_rmse, v_mae = rmse(y_va, pv), mae(y_va, pv)
        sched.step(v_rmse)
        hist.append({"에폭": ep, "학습률": opt.param_groups[0]["lr"], "학습 손실(정규화 MSE)": tot / len(order), "검증 RMSE": v_rmse,
                     "검증 MAE": v_mae, "초": round(time.time() - t0, 1)})
        print(f"  에폭 {ep:>2}  학습 손실 {tot / len(order):.4f}  검증 RMSE {v_rmse:.3f}  MAE {v_mae:.3f}  "
              f"학습률 {opt.param_groups[0]['lr']:.1e} ({time.time() - t0:.0f}초)", flush=True)
        if v_rmse < best - 1e-4:
            best, best_ep, wait = v_rmse, ep, 0
            state = {k_: v.clone() for k_, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                print(f"  조기 종료: 검증 RMSE 가 {cfg['patience']} 에폭 연속 나아지지 않음")
                break
    model.load_state_dict(state)
    print(f"고른 에폭: {best_ep} (검증 RMSE {best:.3f})")
    path = MODEL_DIR / f"cnn_lstm_{name.replace(' ', '')}.pt"
    torch.save({"state": state, "cfg": cfg, "k": k, "y_mu": y_mu, "y_sd": y_sd, "best_epoch": best_ep,
                "norm": D.s, "zones": D.zones, "exo_names": D.exo_names, "history": hist}, path)
    print(f"저장: {path.relative_to(ROOT)}")
    return model, y_mu, y_sd


def load_target(name, D, k):
    path = MODEL_DIR / f"cnn_lstm_{name.replace(' ', '')}.pt"
    if not path.exists():
        return None
    ck = torch.load(path, weights_only=False)
    if ck["k"] != k or ck["zones"] != D.zones or ck["exo_names"] != D.exo_names:
        sys.exit(f"{path.relative_to(ROOT)} 의 설정이 지금 입력과 다르다. 옵션 없이 다시 학습하세요.")
    model = CNNLSTM(len(D.zones), k, D.exo.shape[-1], ck["cfg"])
    model.load_state_dict(ck["state"])
    print(f"\n불러옴: {path.relative_to(ROOT)} (고른 에폭 {ck['best_epoch']}, 다시 학습하지 않음)")
    return model, ck["y_mu"], ck["y_sd"]


def table(rows):
    return pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f")


def main() -> int:
    ap = argparse.ArgumentParser(description="이웃 구역 + 직전 구간 CNN-LSTM")
    ap.add_argument("--k", type=int, default=4, help="이웃 수 (zone_neighbors.py 의 --k 이하)")
    ap.add_argument("--eval-test", action="store_true",
                    help="저장한 가중치로 테스트 기간을 평가한다(가중치가 없으면 먼저 학습). 한 번만 쓴다")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU 스레드 수 (0=기본)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    for p in [FEATURES, NEIGHBORS, PRED_XGB]:
        if not p.exists():
            sys.exit(f"입력이 없습니다: {p.relative_to(ROOT)}")

    g = pd.read_parquet(FEATURES)
    nb = pd.read_csv(NEIGHBORS, encoding="utf-8-sig")
    D = Data(g, nb, args.k)
    print(f"입력: {FEATURES.relative_to(ROOT)} 구역 {len(D.zones)}개 × 구간 {len(D.times):,}개, "
          f"이웃 표 {NEIGHBORS.relative_to(ROOT)} (K={args.k})")
    print("정규화 통계(학습 기간만): " + ", ".join(f"{k}={v:.3f}" for k, v in D.s.items()))
    print("보조 입력: " + ", ".join(D.exo_names))
    if not args.eval_test:
        print("테스트 기간(10월)은 이번 실행에서 평가하지 않는다.")

    xgb_pred = pd.read_parquet(PRED_XGB)
    L = CFG["seq_len"]
    preds, final = [], []
    for name, (y_col, unit) in TARGETS.items():
        y = D.pick if name == "승차 건수" else D.idle
        got = load_target(name, D, args.k) if args.eval_test else None
        model, y_mu, y_sd = got or train_target(name, D, args.k, CFG)
        parts = ["학습", "검증"] + (["테스트"] if args.eval_test else [])
        rows = []
        for part in parts:
            ti, zi = D.samples(y, part, L)
            p = predict(model, D, ti, zi, y_mu, y_sd, L, name == "승차 건수")
            df = pd.DataFrame({"예측 대상": name, "기간": part, "구역": np.array(D.zones)[zi],
                               T: D.times[ti], "실제": y[ti, zi], "CNN-LSTM": p})
            preds.append(df)
            # 세 모델을 같은 행에서 비교한다: train_forecast.py 예측과 (구역, 구간)으로 맞춘다
            x = xgb_pred[(xgb_pred["예측 대상"] == name) & (xgb_pred["기간"] == part)]
            m = x.merge(df[["구역", T, "CNN-LSTM"]], on=["구역", T], how="inner")
            if len(m) != len(x) or len(m) != len(df):
                print(f"  주의: {part} 행 수가 다름 (XGBoost {len(x):,}, CNN-LSTM {len(df):,}, 겹침 {len(m):,})")
            for label, col in [("seasonal naive (베이스라인)", "seasonal naive"),
                               ("XGBoost 규제 후 (예측 모델)", "XGBoost 규제 후"),
                               ("CNN-LSTM (시공간 딥러닝)", "CNN-LSTM")]:
                rows.append({"기간": part, "모델": label, "행 수": len(m),
                             "RMSE": rmse(m["실제"], m[col]), "MAE": mae(m["실제"], m[col])})
        print(f"\n오차 표: {name} ({unit})")
        print(table(rows))
        final += [dict(r, 대상=name) for r in rows if r["기간"] == "테스트"]

    if args.eval_test:
        te = D.times[D.part == "테스트"]
        print(f"\n세 모델 테스트 기간 오차 (요구 8.3): {pd.Timestamp(te.min())} ~ {pd.Timestamp(te.max())}, "
              f"구역 {len(D.zones)}개, 구간 30분")
        for name, (_, unit) in TARGETS.items():
            print(f"\n예측 대상 {name} ({unit})")
            print(table([{k: v for k, v in r.items() if k in ("모델", "행 수", "RMSE", "MAE")}
                         for r in final if r["대상"] == name]))

    PRED_OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(preds, ignore_index=True).to_parquet(PRED_OUT, index=False)
    print(f"\n저장: {PRED_OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
