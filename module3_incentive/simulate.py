"""결정 메모의 기사 반응 가정을 규칙으로 옮겨, 테스트 기간 한 구간 동안 구역별 기사 수 변화를 시뮬레이션한다 (요구 9).

블록 16 response.py 와 같은 것 (그대로 사용):
    배분과 배수       data/allocation.csv, data/interim/allocation_detail.parquet (블록 15: α=0.01, M=1.5, B=1,000, 76·56 가중 0)
    반응 값 범위      낮은 값 1.5%, 높은 값 4% (배수 차이 0.1 당 이웃 구역 빈 택시의 비율, 블록 16 결정)
    반응하는 기사     결정 시각 t 에 이웃 구역 j 의 공급 신호로 잡힌 빈 택시 (정의 A 대기, N=30)
    이동 방향         j 가 z 의 이웃 표(data/zone_neighbors.csv)에 있고 배수_z > 배수_j 일 때만 j → z

블록 16 과 다른 것 (요구 9.2: 규칙을 코드로 구현해 기사 수 변화를 계산):
    블록 16 은 이동 대수를 기댓값(소수)으로 한 번 계산했다: 이동 = r × (배수 차이/0.1) × 공급 신호_j.
    여기서는 택시 한 대씩 규칙을 적용한다.
      1) 구역 j 의 빈 택시 s_j 대가 각각 독립적으로 도착 구역 z 를 고른다.
         z 로 갈 확률 p_jz = r × max(배수_z − 배수_j, 0) / 0.1, 남을 확률 = 1 − Σ_z p_jz
         (Σ p_jz > 1 이면 합이 1 이 되도록 같은 비율로 줄임 = 블록 16 의 유출 상한과 같은 규칙)
      2) 그래서 기사 수는 정수이고, 실행마다 다르다 (다항분포 추첨).
      3) 이를 K 번(기본 1,000번) 되풀이해 구역별 기사 수와 공급 부족량의 평균과 5~95% 범위를 낸다.
      4) 공급 부족량 = max(예측 수요 − 바뀐 기사 수, 0) 을 실행마다 계산한 뒤 평균한다.
         블록 16 은 기댓값 공급으로 부족량을 한 번 계산(max(수요 − E[공급], 0))했으므로,
         부족량이 0 근처인 구역에서는 두 값이 다를 수 있다 (오목·볼록 함수의 평균 차이).
    기사 수의 평균은 블록 16 의 기댓값과 같아야 한다 → 점검 [규칙 7] 로 확인.

입력:
    data/allocation.csv                     블록 15 (보인 구간의 배분이 상세 표와 같은지 확인)
    data/interim/allocation_detail.parquet  블록 15 (배수, 예측 수요, 공급 신호)
    data/zone_neighbors.csv                 블록 10
    data/interim/response_effect.parquet    블록 16 (같은 구간의 기댓값 유입·유출·부족량, 비교용)
출력:
    data/interim/simulation.parquet         반응 값 × 실행 × 구역: 기사 수 전, 유입, 유출, 기사 수 후, 부족량 전, 부족량 후

사용 예:
    python module3_incentive/simulate.py                                   # 2026-10-14 18:00, 1.5% / 4%, 1,000번
    python module3_incentive/simulate.py --interval "2026-10-14 18:00" --low 0.015 --high 0.04 --sims 1000 --seed 17
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
ALLOC = ROOT / "data" / "allocation.csv"
DETAIL = INTERIM / "allocation_detail.parquet"
NEIGH = ROOT / "data" / "zone_neighbors.csv"
EFFECT = INTERIM / "response_effect.parquet"
OUT = INTERIM / "simulation.parquet"
T = "구간 시작 시각"
STEP_M = 0.1
TEST = (pd.Timestamp("2026-10-01"), pd.Timestamp("2026-11-01"))


def table(df: pd.DataFrame) -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_integer_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].map(lambda v: f"{v:,}" if c != "구역" else str(v)).astype(object)
        elif pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype(float)
    return df.to_markdown(index=False, floatfmt=".3f")


def load(show: pd.Timestamp):
    for p, by in [(ALLOC, "allocate.py"), (DETAIL, "allocate.py"), (NEIGH, "zone_neighbors.py"), (EFFECT, "response.py")]:
        if not p.exists():
            sys.exit(f"{p.relative_to(ROOT)} 가 없습니다. {by} 를 먼저 실행하세요.")
    if not (TEST[0] <= show < TEST[1]):
        sys.exit(f"{show} 는 테스트 기간({TEST[0]:%Y-%m-%d} ~ 10-31)이 아닙니다.")
    d = pd.read_parquet(DETAIL)
    d = d[d[T] == show].sort_values("구역").reset_index(drop=True)
    if d.empty:
        sys.exit(f"{show} 구간이 allocation_detail.parquet 에 없습니다.")
    d["구역"] = d["구역"].astype(int)
    a = pd.read_csv(ALLOC, encoding="utf-8-sig", parse_dates=[T])
    a = a[a[T] == show].sort_values("구역").reset_index(drop=True)
    e = pd.read_parquet(EFFECT)
    e = e[e[T] == show].copy()
    e["구역"] = e["구역"].astype(int)
    nb = pd.read_csv(NEIGH, encoding="utf-8-sig")
    nb = nb[nb["순서"] > 0][["구역", "이웃 구역"]].astype(int)
    return d, a, e, nb


def move_prob(m: np.ndarray, adj: np.ndarray, r: float) -> np.ndarray:
    """P[j, z]: 구역 j 의 빈 택시 한 대가 z 로 옮길 확률 (블록 16 respond() 의 이동 비율과 같은 식)."""
    dm = np.clip(m[None, :] - m[:, None], 0, None)        # [j, z] = max(m_z − m_j, 0)
    p = r * (dm / STEP_M) * adj.T                          # adj[z, j] = 1 이면 j 가 z 의 이웃
    tot = p.sum(axis=1, keepdims=True)
    return np.where(tot > 1, p / np.where(tot > 0, tot, 1), p)


def simulate(s: np.ndarray, p: np.ndarray, sims: int, rng: np.random.Generator) -> np.ndarray:
    """택시 한 대씩 도착 구역을 추첨. 반환 F[실행, j, z] = j → z 로 옮긴 택시 수 (정수, j == z 는 0)."""
    nz = len(s)
    f = np.zeros((sims, nz, nz), dtype=np.int64)
    for j in range(nz):
        if s[j] == 0 or p[j].sum() == 0:
            continue
        pv = np.append(p[j], max(1 - p[j].sum(), 0))     # 마지막 칸 = 남음
        f[:, j, :] = rng.multinomial(int(s[j]), pv, size=sims)[:, :nz]
    return f


def main() -> int:
    ap = argparse.ArgumentParser(description="인센티브 적용 전후 구역별 기사 수 시뮬레이션 (테스트 기간 한 구간)")
    ap.add_argument("--interval", default="2026-10-14 18:00", help="시뮬레이션할 테스트 구간 (결정 메모 배분표와 같은 구간)")
    ap.add_argument("--low", type=float, default=0.015, help="낮은 값 r (블록 16 결정 1.5%%)")
    ap.add_argument("--high", type=float, default=0.04, help="높은 값 r (블록 16 결정 4%%)")
    ap.add_argument("--sims", type=int, default=1000, help="되풀이 횟수 K")
    ap.add_argument("--seed", type=int, default=17, help="난수 시드 (같은 시드면 같은 결과)")
    a = ap.parse_args()
    show = pd.Timestamp(a.interval)
    d, alloc, eff, nb = load(show)
    zones = d["구역"].tolist()
    nz = len(zones)
    zi = {z: i for i, z in enumerate(zones)}
    adj = np.zeros((nz, nz))
    for z, j in nb.to_numpy():
        if z in zi and j in zi:
            adj[zi[z], zi[j]] = 1
    m = d["배수"].to_numpy(float)
    s = d["공급 신호"].to_numpy(float)
    dmd = d["예측 수요"].to_numpy(float)
    pay = d["배분"].to_numpy(float)
    short0 = np.clip(dmd - s, 0, None)
    rng = np.random.default_rng(a.seed)
    checks = {}

    # 입력이 블록 15·16 과 같은지
    checks["[입력] allocation.csv 의 이 구간 배분·공급 신호가 상세 표와 같음"] = bool(
        len(alloc) == nz and (alloc["구역"].astype(int).to_numpy() == np.array(zones)).all()
        and np.allclose(alloc["배분"].to_numpy(float), pay) and np.allclose(alloc["공급 신호"].to_numpy(float), s))
    checks["[입력] 공급 신호(빈 택시 수)가 정수"] = bool(np.allclose(s, np.round(s)))
    rs = eff.groupby("반응")["r"].first().to_dict()
    checks["[입력] 반응 값이 블록 16 response_effect 와 같음"] = bool(
        np.isclose(rs.get("낮은 값", np.nan), a.low) and np.isclose(rs.get("높은 값", np.nan), a.high))
    s = np.round(s).astype(np.int64)

    print(f"시뮬레이션 구간 {show:%Y-%m-%d %H:%M} ({show:%a}), {nz}구역, 예산 상한 {d['예산 상한'].iloc[0]:,.0f} 달러, "
          f"이 구간 배분 합계 {pay.sum():,.2f} 달러")
    print(f"반응 값 r: 낮은 값 {a.low:.1%}, 높은 값 {a.high:.1%} (배수 차이 0.1 당 이웃 구역 빈 택시 한 대가 옮길 확률)")
    print(f"되풀이 {a.sims:,}번, 시드 {a.seed}. 기사 수 = 공급 신호로 잡힌 빈 택시 수(대), 부족량 = 구간당 건수")

    # [1] 규칙: 출발 구역별 이동 확률
    print("\n[1] 반응 규칙: 출발 구역 j 의 빈 택시 한 대가 각 도착 구역으로 옮길 확률 (이동 가능한 쌍만)")
    rows = []
    for name, r in [("낮은 값", a.low), ("높은 값", a.high)]:
        p = move_prob(m, adj, r)
        for j, k in zip(*np.nonzero(p > 0)):
            rows.append({"반응": name, "출발 j": zones[j], "도착 z": zones[k], "배수_j": m[j], "배수_z": m[k],
                         "j 빈 택시": int(s[j]), "옮길 확률": p[j, k], "기대 이동(대)": p[j, k] * s[j]})
    print(table(pd.DataFrame(rows)) if rows else "옮길 수 있는 쌍이 없습니다 (이 구간 이웃끼리 배수 차이 없음)")

    res, recs = {}, []
    for name, r in [("낮은 값", a.low), ("높은 값", a.high)]:
        p = move_prob(m, adj, r)
        f = simulate(s, p, a.sims, rng)
        out, inn = f.sum(axis=2), f.sum(axis=1)                 # [실행, 구역]
        s2 = s[None, :] - out + inn
        sh = np.clip(dmd[None, :] - s2, 0, None)
        res[name] = dict(r=r, p=p, f=f, out=out, inn=inn, s=s2, short=sh)
        allowed = (adj.T > 0) & (m[None, :] > m[:, None])       # [j, z]
        checks[f"[{name}] 실행마다 도시 전체 기사 수 보존"] = bool((s2.sum(1) == s.sum()).all())
        checks[f"[{name}] 바뀐 기사 수 >= 0 (정수)"] = bool((s2 >= 0).all())
        checks[f"[{name}] 유출 <= 출발 구역 빈 택시 수"] = bool((out <= s[None, :]).all())
        checks[f"[{name}] 이동은 이웃 표 쌍이면서 배수가 더 높은 쪽으로만"] = bool((f.sum(0)[~allowed] == 0).all())
        # 블록 16 기댓값과 평균이 맞는지: 차이가 표준오차의 4배 + 0.05대 안
        e = eff[eff["반응"] == name].set_index("구역").loc[zones]
        se = inn.std(0) / np.sqrt(a.sims) + out.std(0) / np.sqrt(a.sims)
        gap = np.abs((inn.mean(0) - out.mean(0)) - (e["유입"].to_numpy() - e["유출"].to_numpy()))
        checks[f"[{name}] 평균 순유입이 블록 16 기댓값과 맞음 (규칙 같음)"] = bool((gap <= 4 * se + 0.05).all())
        res[name]["e"] = e
        for k in range(a.sims):
            recs.append(pd.DataFrame({"반응": name, "r": r, "실행": k, "구역": zones, "배수": m, "배분": pay,
                                      "예측 수요": dmd, "기사 수 전": s, "유입": inn[k], "유출": out[k],
                                      "기사 수 후": s2[k], "부족량 전": short0, "부족량 후": sh[k]}))

    # [2] 한 번 실행한 결과 (정수 기사 수)
    for name in res:
        rr = res[name]
        t = pd.DataFrame({"구역": zones, "예측 수요": dmd, "배수": m, "배분": pay, "기사 수 전": s,
                          "유입": rr["inn"][0], "유출": rr["out"][0], "기사 수 후": rr["s"][0],
                          "부족량 전": short0, "부족량 후": rr["short"][0]})
        t["부족량 변화"] = t["부족량 후"] - t["부족량 전"]
        t = t.sort_values("부족량 전", ascending=False)
        print(f"\n[2-{name}] 한 번 실행(실행 0)한 결과: 구역별 기사 수(대, 정수)와 공급 부족량(건) — 배분 단위 달러")
        print(table(t))
        f0 = rr["f"][0]
        pairs = sorted([(zones[j], zones[k], int(f0[j, k])) for j, k in zip(*np.nonzero(f0))], key=lambda x: -x[2])
        print("- 옮긴 택시 (출발 → 도착: 대): " + (", ".join(f"{x}→{y}: {v}" for x, y, v in pairs) or "없음"))

    # [3] 되풀이 결과: 적용 전 vs 후 (평균과 5~95% 범위)
    print(f"\n[3] {a.sims:,}번 되풀이: 구역별 기사 수와 공급 부족량, 적용 전 vs 후 (기사 수는 대, 부족량은 건)")
    rows = []
    for i, z in enumerate(zones):
        row = {"구역": z, "예측 수요": dmd[i], "배수": m[i], "기사 수 전": int(s[i]), "부족량 전": short0[i]}
        for name, rr in res.items():
            lo, hi = np.percentile(rr["s"][:, i], [5, 95])
            row[f"기사 수 후 평균({name})"] = rr["s"][:, i].mean()
            row[f"기사 수 후 5~95%({name})"] = f"{lo:.0f}~{hi:.0f}"
            row[f"부족량 후 평균({name})"] = rr["short"][:, i].mean()
        rows.append(row)
    t3 = pd.DataFrame(rows).sort_values("부족량 전", ascending=False)
    for name in res:
        t3[f"부족량 변화({name})"] = t3[f"부족량 후 평균({name})"] - t3["부족량 전"]
    print(table(t3[["구역", "예측 수요", "배수", "기사 수 전"] + [c for c in t3.columns if "기사 수 후" in c]]))
    print(table(t3[["구역", "부족량 전"] + [c for c in t3.columns if "부족량 후" in c or "부족량 변화" in c]]))

    # [4] 도시 전체와 출발 구역
    print("\n[4] 도시 전체(20개 구역 합): 적용 전 vs 후 (되풀이 평균, 괄호는 5~95%)")
    inc = m > 1 + 1e-9
    rows = [{"경우": "적용 전", "기사 수 합계": int(s.sum()), "옮긴 택시": "0", "공급 부족량 합계": f"{short0.sum():.3f}",
             "인센티브 구역 부족량 변화": "0", "그 밖(출발) 구역 부족량 변화": "0"}]
    for name, rr in res.items():
        moved = rr["inn"].sum(1)
        tot = rr["short"].sum(1)
        d_inc = ((rr["short"] - short0) * inc).sum(1)
        d_org = ((rr["short"] - short0) * ~inc).sum(1)
        q = lambda v: f"{v.mean():.3f} ({np.percentile(v, 5):.1f}~{np.percentile(v, 95):.1f})"  # noqa: E731
        rows.append({"경우": f"{name} {rr['r']:.1%}",
                     "기사 수 합계": int(rr["s"][0].sum()), "옮긴 택시": q(moved), "공급 부족량 합계": q(tot),
                     "인센티브 구역 부족량 변화": q(d_inc), "그 밖(출발) 구역 부족량 변화": q(d_org)})
    print(table(pd.DataFrame(rows)))
    print(f"- 인센티브 구역 = 이 구간 배수 > 1 인 구역 {[z for z, k in zip(zones, inc) if k]}, 출발 구역(배수 1) = 나머지")
    for name, rr in res.items():
        p_any = (rr["inn"].sum(1) == 0).mean()
        print(f"- {name}: 한 대도 옮기지 않은 실행 비율 {p_any:.3f}")

    # [5] 블록 16 기댓값과 비교
    print("\n[5] 블록 16 예상 효과(기댓값 한 번 계산)와 이 시뮬레이션(정수, 되풀이 평균) 비교 — 움직임이 있는 구역")
    rows = []
    for name, rr in res.items():
        e = rr["e"]
        for i, z in enumerate(zones):
            if e["유입"].iloc[i] + e["유출"].iloc[i] < 1e-6 and rr["inn"][:, i].max() + rr["out"][:, i].max() == 0:
                continue
            rows.append({"반응": name, "구역": z, "순유입 기댓값(블록16)": e["유입"].iloc[i] - e["유출"].iloc[i],
                         "순유입 평균(시뮬)": (rr["inn"][:, i] - rr["out"][:, i]).mean(),
                         "부족량 후(블록16)": e["부족량 후"].iloc[i], "부족량 후 평균(시뮬)": rr["short"][:, i].mean(),
                         "부족량 차이(시뮬−블록16)": rr["short"][:, i].mean() - e["부족량 후"].iloc[i],
                         "부족량 줄어든 실행 비율": (rr["short"][:, i] < short0[i] - 1e-9).mean(),
                         "부족량 늘어난 실행 비율": (rr["short"][:, i] > short0[i] + 1e-9).mean()})
    print(table(pd.DataFrame(rows)))

    print("\n규칙 점검")
    for k, v in checks.items():
        print(f"- {k}: {'통과' if v else '실패'}")
    pd.concat(recs).assign(**{T: show}).to_parquet(OUT, index=False)
    print(f"\n저장: {OUT.relative_to(ROOT)} ({len(recs) * nz:,}행)")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
