"""가정한 기사 반응의 범위(낮은 값, 높은 값)로 구역별 공급 부족량의 예상 효과를 계산한다 (요구 7.6~7.10).

반응 규칙 (인센티브는 배분 뒤 정해진 값을 그대로 쓴다. 블록 15 allocation_detail.parquet 의 `배수`):
    반응하는 기사 = 구간 시작 시각 t 에 이웃 구역 j 의 공급 신호로 잡힌 빈 택시 (정의 A 대기, N=30)
    j 는 목표 구역 z 의 이웃 표(data/zone_neighbors.csv, z 마다 4개)에 있는 구역
    이동 = r × (max(배수_z − 배수_j, 0) / 0.1) × 공급 신호_j        (r: 배수 차이 0.1 당 이동 비율)
           → 이웃 구역도 인센티브를 받으면 차이만큼만 움직인다 (같은 배수면 0)
    한 구역에서 나가는 합계가 그 구역 공급 신호를 넘으면 같은 비율로 줄인다
    바뀐 공급 = 공급 신호 − 유출 + 유입   (도시 전체 공급은 그대로, 새로 운행을 시작하는 기사는 넣지 않음)
    공급 부족량 = max(예측 수요 − 공급, 0) 를 적용 전, 낮은 값, 높은 값에서 각각 계산
    기사 수는 기댓값(소수)으로 둔다. 정수 기사 단위 시뮬레이션은 블록 17 (요구 9).

입력:
    data/interim/allocation_detail.parquet  allocate.py 산출물 (테스트 기간 구역 × 구간)
    data/zone_neighbors.csv                 zone_neighbors.py 산출물
    data/interim/vehicle_trips.parquet      --baseline 에서만 (검증 기간 9월, 평소 이동 비율)
출력:
    data/interim/response_effect.parquet    구간 × 구역 × 반응 값별 유입, 유출, 바뀐 공급, 공급 부족량 (블록 17 입력)

사용 예:
    python module3_incentive/response.py --baseline                  # 9월 빈 택시가 이웃 구역에서 다음 손님을 태운 비율 (범위 근거)
    python module3_incentive/response.py --low 0.015 --high 0.04     # 범위 양 끝의 예상 효과
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "module3_incentive"))
sys.path.insert(0, str(ROOT / "module1_preprocessing"))
import imbalance as im  # noqa: E402
import allocate as al  # noqa: E402

INTERIM = ROOT / "data" / "interim"
DETAIL = INTERIM / "allocation_detail.parquet"
NEIGH = ROOT / "data" / "zone_neighbors.csv"
OUT = INTERIM / "response_effect.parquet"
T = im.T
STEP_M = 0.1                       # 반응 값의 기준: 배수 차이 0.1


def table(df: pd.DataFrame) -> str:
    return im.table(df)


def neighbors() -> pd.DataFrame:
    nb = pd.read_csv(NEIGH, encoding="utf-8-sig")
    nb = nb[nb["순서"] > 0][["구역", "이웃 구역", "관계"]].astype({"구역": int, "이웃 구역": int})
    return nb


def respond(m: np.ndarray, s: np.ndarray, adj: np.ndarray, r: float):
    """m, s: [구간, 구역] 배수와 공급 신호. adj[z, j] = 1 이면 j 가 z 의 이웃 (j 기사가 z 로 갈 수 있음).

    반환: 이동량 F[구간, j(출발), z(도착)], 유입, 유출, 바뀐 공급.
    """
    dm = np.clip(m[:, None, :] - m[:, :, None], 0, None)          # [t, j, z] = max(m_z − m_j, 0)
    f = r * (dm / STEP_M) * adj.T[None, :, :] * s[:, :, None]      # j 의 공급 신호에 비례
    out = f.sum(axis=2)
    scale = np.where(out > s, s / np.where(out > 0, out, 1), 1.0)  # 유출 <= 공급 신호
    f = f * scale[:, :, None]
    out = f.sum(axis=2)
    inn = f.sum(axis=1)
    return f, inn, out, s - out + inn


def baseline(zones: list[int], nb: pd.DataFrame) -> None:
    """검증 기간(9월): 구간 시작 시각에 구역 j 공급 신호로 잡힌 빈 택시가 그 구간 안에 어느 구역에서 다음 승차했는지."""
    vt = im.vehicle_trips()
    d = vt[vt["하차 구역"].isin(zones)]
    zi = d["하차 구역"].map({z: i for i, z in enumerate(zones)}).to_numpy(dtype=int)
    first = im.slot(d["하차 시각"]) + 1
    lim_n = im.slot(d["하차 시각"] + pd.Timedelta(minutes=30))
    ts = im.slot(d["다음 승차 시각"])
    vs, ve = int((im.VAL[0] - im.START) / im.STEP), int((im.VAL[1] - im.START) / im.STEP)
    # 공급 신호로 잡힌 구간 수 (분모) — supply_signal 과 같은 정의
    sup, _ = im.supply_signal(vt, zones, 30, "idle")
    denom = sup[:, vs:ve].sum(axis=1)
    # 잡혀 있던 구간 ts 안에 다음 승차 (분자): first <= ts <= lim_n
    hit = (ts >= first) & (ts <= lim_n) & (ts >= vs) & (ts < ve)
    k = d["다음 승차 구역"].to_numpy(dtype="float64")
    df = pd.DataFrame({"j": np.array(zones)[zi[hit]], "k": k[hit]})
    cnt = df.groupby(["j", "k"]).size()
    nbset = set(map(tuple, nb[["이웃 구역", "구역"]].to_numpy()))   # (출발 j, 도착 z): j 가 z 의 이웃
    rows = []
    for i, j in enumerate(zones):
        c = cnt.loc[j] if j in cnt.index.get_level_values(0) else pd.Series(dtype=float)
        same = c.get(float(j), 0)
        to_nb = sum(v for kk, v in c.items() if (j, int(kk)) in nbset)
        rows.append({"출발 구역": j, "공급 신호 합(대·구간)": int(denom[i]),
                     "같은 구역 승차": same / denom[i], "이웃 표 구역으로 가서 승차": to_nb / denom[i],
                     "그 밖 구역 승차": (c.sum() - same - to_nb) / denom[i]})
    out = pd.DataFrame(rows)
    tot = out["공급 신호 합(대·구간)"].sum()
    print(f"검증 기간 {im.VAL[0]:%Y-%m-%d} ~ {im.VAL[1] - pd.Timedelta(days=1):%Y-%m-%d} (테스트 10월 미사용), 공급 신호 A 대기 N=30")
    print("빈 택시 1대가 공급 신호에 잡힌 30분 구간 안에, 다음 손님을 어디서 태웠는지 (비율, 인센티브 없는 평소 이동)")
    print("이웃 표 구역 = 그 택시가 있던 구역 j 를 이웃으로 둔 구역 z (반응 규칙이 j → z 이동을 허용하는 곳)")
    print(table(out))
    for c in ["같은 구역 승차", "이웃 표 구역으로 가서 승차", "그 밖 구역 승차"]:
        print(f"- 전체 가중 평균 {c}: {(out[c] * out['공급 신호 합(대·구간)']).sum() / tot:.4f}")
    pair = cnt.rename("건수").reset_index()
    pair["k"] = pair["k"].astype(int)
    pair = pair[[(a, b) in nbset for a, b in zip(pair["j"], pair["k"])]]
    pair["비율"] = pair["건수"] / pair["j"].map(dict(zip(zones, denom)))
    print("\n이웃 쌍별 평소 이동 비율 상위 15 (j → z)")
    print(table(pair.sort_values("비율", ascending=False).head(15).rename(columns={"j": "출발 j", "k": "도착 z"})))


def effect(low: float, high: float, alpha: float, mult_cap: float, show: pd.Timestamp) -> int:
    if not DETAIL.exists():
        sys.exit(f"{DETAIL.relative_to(ROOT)} 가 없습니다. allocate.py 를 먼저 실행하세요.")
    x = pd.read_parquet(DETAIL).sort_values([T, "구역"])
    zones = sorted(x["구역"].astype(int).unique())
    times = np.sort(x[T].unique())
    nz, ns = len(zones), len(times)
    nb = neighbors()
    zi = {z: i for i, z in enumerate(zones)}
    adj = np.zeros((nz, nz))
    for z, j in nb[["구역", "이웃 구역"]].to_numpy():
        if z in zi and j in zi:
            adj[zi[z], zi[j]] = 1
    piv = lambda c: x.pivot(index=T, columns="구역", values=c).loc[times, zones].to_numpy(dtype=float)  # noqa: E731
    m, s, dmd, pay = piv("배수"), piv("공급 신호"), piv("예측 수요"), piv("배분")
    budget = float(x["예산 상한"].iloc[0])
    weight = x.groupby("구역")["가중"].first().to_dict()
    weight = {int(z): w for z, w in weight.items() if w != 1}

    short0 = np.clip(dmd - s, 0, None)
    res, ok = {}, True
    for name, r in [("낮은 값", low), ("높은 값", high)]:
        f, inn, out, s2 = respond(m, s, adj, r)
        res[name] = dict(r=r, f=f, inn=inn, out=out, s=s2, short=np.clip(dmd - s2, 0, None))
        # 점검
        moves_ok = bool(((f.sum(axis=(0)) > 0) <= (adj.T > 0)).all())
        rules = {
            f"[{name}] 구간마다 도시 전체 공급 합계 보존": bool(np.allclose(s2.sum(1), s.sum(1))),
            f"[{name}] 바뀐 공급 >= 0": bool((s2 >= -1e-9).all()),
            f"[{name}] 유출 <= 공급 신호": bool((out <= s + 1e-9).all()),
            f"[{name}] 이동은 이웃 표에 있는 쌍만": moves_ok,
            f"[{name}] 배수가 더 높은 구역으로만 이동": bool((f[np.broadcast_to((m[:, None, :] <= m[:, :, None]), f.shape)] == 0).all()),
        }
        for k, v in rules.items():
            print(f"- {k}: {'통과' if v else '실패'}")
            ok &= v

    print(f"\n테스트 기간 {pd.Timestamp(times[0]):%Y-%m-%d} ~ {pd.Timestamp(times[-1]):%Y-%m-%d}, {nz}구역 × {ns:,}구간, 예산 상한 {budget:,.0f} 달러/구간")
    print(f"반응 규칙: 이웃 구역 j 의 빈 택시(공급 신호) 가운데 r × (배수_z − 배수_j)/0.1 이 구역 z 로 이동")
    print(f"반응 값 r: 낮은 값 {low:.3%}, 높은 값 {high:.3%} (배수 차이 0.1 당 이웃 구역 빈 택시의 비율)")

    def zone_table(idx, avg: bool) -> pd.DataFrame:
        agg = (lambda a: a[idx].mean(0)) if avg else (lambda a: a[idx][0])
        t = pd.DataFrame({"구역": zones, "예측 수요": agg(dmd), "공급 신호": agg(s), "배수": agg(m), "배분": agg(pay),
                          "부족량 전": agg(short0)})
        for n in res:
            t[f"유입({n})"] = agg(res[n]["inn"])
            t[f"유출({n})"] = agg(res[n]["out"])
            t[f"부족량({n})"] = agg(res[n]["short"])
        t["변화(낮은 값)"] = t["부족량(낮은 값)"] - t["부족량 전"]
        t["변화(높은 값)"] = t["부족량(높은 값)"] - t["부족량 전"]
        for c, n in [("부족량 전", "순위 전"), ("부족량(낮은 값)", "순위(낮은 값)"), ("부족량(높은 값)", "순위(높은 값)")]:
            t[n] = t[c].rank(ascending=False, method="min").astype(int)
        return t.sort_values("부족량 전", ascending=False)

    cols1 = ["구역", "예측 수요", "공급 신호", "배수", "배분", "유입(낮은 값)", "유입(높은 값)", "유출(낮은 값)", "유출(높은 값)"]
    cols2 = ["구역", "부족량 전", "부족량(낮은 값)", "부족량(높은 값)", "변화(낮은 값)", "변화(높은 값)",
             "순위 전", "순위(낮은 값)", "순위(높은 값)"]

    k = np.where(times == np.datetime64(show))[0]
    if len(k):
        t = zone_table(k, avg=False)
        print(f"\n[1] 보인 구간 {show:%Y-%m-%d %H:%M} ({show:%a}) 구역별 이동 (대, 기댓값) — 배분 단위 달러")
        print(table(t[cols1]))
        print(f"\n[2] 같은 구간 구역별 공급 부족량 (구간당 건수)")
        print(table(t[cols2]))
        i = k[0]
        for n in res:
            f = res[n]["f"][i]
            pairs = [(zones[a], zones[b], f[a, b]) for a, b in zip(*np.nonzero(f > 1e-9))]
            pairs.sort(key=lambda p: -p[2])
            print(f"- {n} 이동 쌍 (출발 → 도착: 대): " + ", ".join(f"{a}→{b}: {v:.2f}" for a, b, v in pairs[:12]))
    else:
        print(f"\n보인 구간 {show} 이 테스트 기간에 없습니다")

    print("\n[3] 도시 전체(20개 구역 합) 공급과 공급 부족량 (구간당 평균, 건)")
    inc = (m > 1 + 1e-9)                                      # 인센티브를 받은 칸
    rows = []
    for n, rr in [("적용 전", None)] + list(res.items()):
        sh = short0 if rr is None else rr["short"]
        ss = s if rr is None else rr["s"]
        moved = 0 if rr is None else rr["inn"].sum(1).mean()
        d_inc = 0 if rr is None else ((rr["short"] - short0) * inc).sum(1).mean()
        d_org = 0 if rr is None else ((rr["short"] - short0) * ~inc).sum(1).mean()
        rows.append({"경우": n, "공급 합계": ss.sum(1).mean(), "이동한 택시": moved, "공급 부족량 합계": sh.sum(1).mean(),
                     "인센티브 구역 부족량 변화": d_inc, "그 밖(출발) 구역 부족량 변화": d_org})
    print(table(pd.DataFrame(rows)))
    for n, rr in res.items():
        new_short = ((rr["short"] > 1e-9) & (short0 <= 1e-9)).sum()
        print(f"- {n}: 이동 때문에 부족이 새로 생긴 칸 {new_short:,} / {nz * ns:,}, "
              f"출발 구역 부족량 증가 합계 {(np.clip(rr['short'] - short0, 0, None) * ~inc).sum():,.1f}건")

    t = zone_table(np.arange(ns), avg=True)
    print(f"\n[4] 테스트 기간 구역별 평균 (구간당, 이동은 대, 부족량은 건)")
    print(table(t[cols1]))
    print(table(t[cols2]))
    tot_pay = pay.sum(0)
    eff = pd.DataFrame({"구역": zones, "배분 합계": tot_pay})
    for n in res:
        eff[f"부족 감소 합계({n})"] = (short0 - res[n]["short"]).sum(0)
        eff[f"100달러당 감소({n})"] = np.where(tot_pay > 0, eff[f"부족 감소 합계({n})"] / np.where(tot_pay > 0, tot_pay, 1) * 100, np.nan)
    print("\n[5] 구역별 배분 100달러당 공급 부족 감소 (테스트 기간 합계 기준, 출발 구역 증가는 [3] 참고)")
    print(table(eff[eff["배분 합계"] > 0].sort_values("배분 합계", ascending=False)))

    print("\n[6] 범위 양 끝 비교: 반응 뒤 공급으로 배분을 다시 정하면 (한 번만, 같은 함수·상한)")
    base_share = tot_pay / tot_pay.sum()
    cmp = pd.DataFrame({"구역": zones, "원래 배분 비중": base_share})
    totals = {}
    long = x[[T, "구역", "예측 수요", "평균_요금"]].copy()
    for n, rr in res.items():
        s2 = pd.DataFrame(rr["s"], index=times, columns=zones).stack().rename("공급 신호").reset_index()
        s2.columns = [T, "구역", "공급 신호"]
        y = al.allocate(long.merge(s2, on=[T, "구역"]), alpha, mult_cap, budget, weight)
        p2 = y.groupby("구역")["배분"].sum().reindex(zones).to_numpy()
        cmp[f"다시 정한 배분 비중({n})"] = p2 / p2.sum()
        totals[n] = p2.sum()
    cmp["순위 원래"] = cmp["원래 배분 비중"].rank(ascending=False, method="min").astype(int)
    for n in res:
        cmp[f"순위({n})"] = cmp[f"다시 정한 배분 비중({n})"].rank(ascending=False, method="min").astype(int)
    print(table(cmp[cmp["원래 배분 비중"] > 0.001].sort_values("원래 배분 비중", ascending=False)))
    print(f"- 기간 배분 합계: 원래 {tot_pay.sum():,.2f}, "
          + ", ".join(f"{n} {v:,.2f} ({v / tot_pay.sum() - 1:+.3f})" for n, v in totals.items()))
    same_rank = (t["순위(낮은 값)"] == t["순위(높은 값)"]).all()
    print(f"- 테스트 기간 평균 부족량 순위가 낮은 값과 높은 값에서 같은가: {'같음' if same_rank else '다름'}")

    # 블록 17 입력 저장
    recs = []
    for n, rr in res.items():
        recs.append(pd.DataFrame({T: np.repeat(times, nz), "구역": np.tile(zones, ns), "반응": n, "r": rr["r"],
                                  "배수": m.reshape(-1), "예측 수요": dmd.reshape(-1), "공급 신호": s.reshape(-1),
                                  "유입": rr["inn"].reshape(-1), "유출": rr["out"].reshape(-1),
                                  "바뀐 공급": rr["s"].reshape(-1), "부족량 전": short0.reshape(-1),
                                  "부족량 후": rr["short"].reshape(-1)}))
    pd.concat(recs).to_parquet(OUT, index=False)
    print(f"\n저장: {OUT.relative_to(ROOT)}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="기사 반응 범위 양 끝의 예상 효과")
    ap.add_argument("--baseline", action="store_true", help="검증 기간(9월) 평소 이웃 구역 이동 비율 (범위 근거)")
    ap.add_argument("--low", type=float, help="낮은 값 r (배수 차이 0.1 당 이웃 구역 빈 택시 이동 비율, 예 0.015)")
    ap.add_argument("--high", type=float, help="높은 값 r (예 0.04)")
    ap.add_argument("--alpha", type=float, default=0.01, help="allocate.py 와 같은 α (배분 다시 정하기에만 사용)")
    ap.add_argument("--mult-cap", type=float, default=1.5, help="allocate.py 와 같은 M")
    ap.add_argument("--show", default="2026-10-14 18:00", help="구역별 표를 보일 테스트 구간 (배분표와 같은 구간)")
    a = ap.parse_args()
    if a.baseline:
        _, zones = im.load_demand()
        baseline(zones, neighbors())
        return 0
    if a.low is None or a.high is None or not (0 <= a.low <= a.high):
        ap.error("--baseline 또는 0 <= --low <= --high 를 주세요")
    return effect(a.low, a.high, a.alpha, a.mult_cap, pd.Timestamp(a.show))


if __name__ == "__main__":
    sys.exit(main())
