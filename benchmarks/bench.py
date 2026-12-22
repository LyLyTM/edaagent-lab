"""Benchmark 8 bang cho edaagent-lab. Chay: python3 -m benchmarks.bench"""
import random
import time
from fractions import Fraction

from edaagent.core import (
    Design, anneal, anneal_vector, enumerate_3d, enumerate_all, evaluate,
    hill_climb, pareto_frontier, random_design, random_search, scalar_cost,
)


def fmt(fr):
    return f"{float(fr):.4f}"


def main():
    t0 = time.time()
    # Census chinh: 6 thiet ke n=5 tren 4x4 (524160 placement/thiet ke)
    designs = [random_design(random.Random(1000 + s), 4, 4, 5, 7)
               for s in range(6)]
    censuses = [enumerate_all(d) for d in designs]
    print(f"[census 6 thiet ke xong sau {time.time()-t0:.0f}s]")

    print("\n== Bang 1: flow tuan tu (HPWL truoc, route sau) vs dong thoi ==")
    print("seed hpwl_min ties seq_first seq_besttie joint gap_first% gap_besttie%")
    gaps_f, gaps_b = [], []
    for s, cen in enumerate(censuses):
        hp_min = min(m["hpwl"] for _, m in cen)
        ties = [m for _, m in cen if m["hpwl"] == hp_min]
        seq_first = scalar_cost(ties[0])
        seq_best = min(scalar_cost(m) for m in ties)
        joint = min(scalar_cost(m) for _, m in cen)
        gaps_f.append(Fraction(seq_first - joint, joint))
        gaps_b.append(Fraction(seq_best - joint, joint))
        print(s, hp_min, len(ties), seq_first, seq_best, joint,
              fmt(gaps_f[-1] * 100), fmt(gaps_b[-1] * 100))
    print("TB gap first/besttie %:", fmt(sum(gaps_f) / 6 * 100),
          fmt(sum(gaps_b) / 6 * 100))

    print("\n== Bang 2: DRC overflow -- ti le placement sach ==")
    print("seed clean% hpwl_tie_clean% joint_overflow min_overflow")
    for s, cen in enumerate(censuses):
        hp_min = min(m["hpwl"] for _, m in cen)
        ties = [m for _, m in cen if m["hpwl"] == hp_min]
        clean = Fraction(sum(1 for _, m in cen if m["overflow"] == 0), len(cen))
        tie_clean = Fraction(sum(1 for m in ties if m["overflow"] == 0), len(ties))
        joint_m = min(cen, key=lambda pm: scalar_cost(pm[1]))[1]
        min_ov = min(m["overflow"] for _, m in cen)
        print(s, fmt(clean * 100), fmt(tie_clean * 100),
              joint_m["overflow"], min_ov)

    print("\n== Bang 3: phat overflow lambda -- danh doi wire/overflow ==")
    print("lambda wire_TB overflow_TB delay_TB (toi uu dong thoi, 6 thiet ke)")
    for lam in (0, 1, 2, 4, 8, 16, 64):
        ws = os_ = ds = 0
        for cen in censuses:
            m = min(cen, key=lambda pm: scalar_cost(pm[1], lam=lam))[1]
            ws += m["wire"]; os_ += m["overflow"]; ds += m["delay"]
        print(lam, fmt(Fraction(ws, 6)), fmt(Fraction(os_, 6)),
              fmt(Fraction(ds, 6)))

    print("\n== Bang 4: agent chi thay feedback -- tim toi uu chinh xac ==")
    print("phuong phap ngan sach ti_le_trung_toi_uu gap_TB% evals_TB")
    joints = [min(scalar_cost(m) for _, m in cen) for cen in censuses]
    for name, fn, budget in (
            ("random", lambda d, r: random_search(d, 2000, r), 2000),
            ("hill", lambda d, r: hill_climb(d, r), None),
            ("anneal", lambda d, r: anneal(d, 2000, r), 2000),
            ("anneal_vector", lambda d, r: anneal_vector(d, 2000, r), 2000)):
        hits = total = 0
        gap_sum = Fraction(0)
        eval_sum = 0
        for di, d in enumerate(designs):
            for s in range(10):
                _, c, ev = fn(d, random.Random(5000 + 97 * s + di))
                hits += c == joints[di]
                total += 1
                gap_sum += Fraction(c - joints[di], joints[di])
                eval_sum += ev
        print(name, budget or "hoi-tu", fmt(Fraction(hits, total)),
              fmt(gap_sum / total * 100), fmt(Fraction(eval_sum, total)))

    print("\n== Bang 5: feedback vo huong vs vector, thiet ke lon hon ==")
    print("n budget scalar_gap% vector_gap% (so voi tot nhat tim duoc, 8 thiet ke)")
    for n, W, H, nets, budget in ((7, 5, 4, 10, 4000), (9, 5, 5, 14, 8000),
                                  (12, 6, 5, 18, 12000)):
        gs = gv = Fraction(0)
        for s in range(8):
            d = random_design(random.Random(2000 + 31 * s + n), W, H, n, nets)
            cs = [anneal(d, budget, random.Random(k))[1] for k in range(3)]
            cv = [anneal_vector(d, budget, random.Random(k))[1]
                  for k in range(3)]
            best = min(cs + cv)
            gs += sum(Fraction(c - best, best) for c in cs) / 3
            gv += sum(Fraction(c - best, best) for c in cv) / 3
        print(n, budget, fmt(gs / 8 * 100), fmt(gv / 8 * 100))

    print("\n== Bang 6: timing-aware (mu) -- delay vs wire ==")
    print("mu wire_TB delay_TB overflow_TB")
    for mu in (0, 1, 2, 4, 8, 16):
        ws = ds = os_ = 0
        for cen in censuses:
            m = min(cen, key=lambda pm: scalar_cost(pm[1], mu=mu))[1]
            ws += m["wire"]; ds += m["delay"]; os_ += m["overflow"]
        print(mu, fmt(Fraction(ws, 6)), fmt(Fraction(ds, 6)),
              fmt(Fraction(os_, 6)))

    print("\n== Bang 7: Pareto frontier chinh xac (wire, overflow, delay) ==")
    print("seed frontier_size diem_kha_thi_phan_biet ti_le_placement_tren_frontier%")
    for s, cen in enumerate(censuses):
        frontier, seen = pareto_frontier(cen, ("wire", "overflow", "delay"))
        on = sum(seen[t] for t in frontier)
        print(s, len(frontier), len(seen), fmt(Fraction(on, len(cen)) * 100))

    print("\n== Bang 8: chuyen giao scaffold + xep chong 3D ==")
    # Scaffold: layout tot nhat cua thiet ke A lam diem khoi dau cho B
    # (cung n/luoi, netlist khac) vs khoi dau ngau nhien, cung ngan sach.
    print("-- transfer: anneal 1500 eval, gap TB % so toi uu cua B")
    g_cold = g_warm = Fraction(0)
    trials = 0
    for s in range(6):
        d_a, d_b = designs[s], designs[(s + 1) % 6]
        best_a = min(censuses[s], key=lambda pm: scalar_cost(pm[1]))[0]
        for k in range(5):
            _, c_cold, _ = anneal(d_b, 1500, random.Random(700 + k))
            _, c_warm, _ = anneal(d_b, 1500, random.Random(700 + k),
                                  start=best_a)
            g_cold += Fraction(c_cold - joints[(s + 1) % 6], joints[(s + 1) % 6])
            g_warm += Fraction(c_warm - joints[(s + 1) % 6], joints[(s + 1) % 6])
            trials += 1
    print("cold", fmt(g_cold / trials * 100), "warm(scaffold A)", fmt(g_warm / trials * 100))
    # 3D: n=5, hai die 3x3 (footprint 9) vs 2D 4x4 (footprint 16)
    print("-- 3D: footprint 9 vs 16 (-43,75%), wire/delay toi uu dong thoi")
    print("seed wire2D delay2D ov2D wire3D delay3D ov3D cost2D cost3D")
    for s, d in enumerate(designs):
        d3 = Design(3, 3, 5, d.nets)
        cen3 = enumerate_3d(d3)
        m3 = min(cen3, key=lambda pm: scalar_cost(pm[1]))[1]
        m2 = min(censuses[s], key=lambda pm: scalar_cost(pm[1]))[1]
        print(s, m2["wire"], m2["delay"], m2["overflow"],
              m3["wire"], m3["delay"], m3["overflow"],
              scalar_cost(m2), scalar_cost(m3))
    print(f"\n[tong thoi gian {time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
