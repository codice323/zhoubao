# 本程序及代码是在AI工具辅助下完成的。
# AI工具名称:OpenAI Codex / Antigravity,版本/型号:Codex / Gemini（云端版本未公开）,开发机构/公司:OpenAI / Google,版本发布日期:未公开（使用日期:2026-11-27—2026-11-29）
# 说明：数学模型、约束定义与参数口径由参赛队独立设计与核验，AI 工具仅用于代码调试、断言检查与绘图辅助。
"""用法：python 复算.py [附件.xlsx]。依赖 numpy、pandas、openpyxl、scipy、matplotlib。"""
from collections import Counter
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from attachment_schema import (apply_product_corrections, default_book,
                               read_sites, service_hours, shift_multiplier,
                               site_technical_eligibility, validate_workbook)

OUT = Path(__file__).resolve().parent
book = Path(sys.argv[1]) if len(sys.argv) > 1 else default_book(OUT.parent)


def sheet(i):
    return pd.read_excel(book, sheet_name=i, header=1, index_col=0)


p, _, matrix, rules = [sheet(i) for i in range(1, 5)]
s = read_sites(book)
p.columns = ["型号", "机型", "厂商", "自由度", "负载", "速度", "续航", "误差", "感知", "泛化", "IP", "防爆",
             "单价", "年运维", "质保", "TRL", "产能"]
p = apply_product_corrections(p)
cfg = pd.read_excel(book, sheet_name=5, header=1).set_index("参数名称")["取值"]
validate_workbook(p, s, matrix, rules, cfg)
s = s.rename(columns={"任务量": "需求"})

year_budget = cfg["2027 年度额度"]
net_limit = year_budget * cfg["采购支出占比上限"]
budget3 = cfg["专项资金总额"]
op_limit = cfg["首年运维预算上限"]
target = cfg["场景覆盖率下限"]
life = int(cfg["设备设计寿命"])
rate = cfg["折现率"]
site_ids = list(s.index)
scenes = list(s["场景"].unique())
scene_idx = s["场景"].map({c: i for i, c in enumerate(scenes)}).to_numpy()
risk_mask = s["风险"].isin(["R4", "R5"]).to_numpy()
demand = s["需求"].to_numpy()
by_scene = np.eye(len(scenes))[scene_idx].T
scene_demand = by_scene @ demand
gross = p["单价"] * cfg["技术降价系数（2027）"]
net = gross - np.minimum(gross * cfg["2027 年购置补贴比例"], cfg["单台补贴上限"])
op = np.array([p["年运维"] * cfg["运维成本年增系数"] ** a *
               (1 - cfg["质保期内运维减免"] * (p["质保"] > a)) for a in range(life)])
discount = (1 + rate) ** (-np.arange(1, life + 1, dtype=float))
base_lcc = net + discount @ op - gross * cfg["残值率"] * discount[-1]

# 5 年设计寿命对照参数（按附件 4 口径）
discount5 = (1 + rate) ** (-np.arange(1, 6, dtype=float))
base_lcc5 = net + discount5 @ op[:5] - gross * cfg["残值率"] * discount5[-1]

hours = s["时段"].map(service_hours)
elig_df = site_technical_eligibility(p, s, matrix, rules, ip_col="IP", err_col="误差", include_r4_chem=True)


def build_options(pool, shift_threshold=12):
    """按站构造单型号采购选项并安全支配剪枝（含换电台数与适配分并列判据）。"""
    records = []
    for i, (station, row) in enumerate(s.iterrows()):
        ids = [pid for pid in p.index[elig_df.loc[station]] if pid in pool]
        shift = shift_multiplier(row["时段"], shift_threshold)
        power = cfg["单台日均能耗"] * shift / 2 * 365 * cfg["电价"] / 10000
        coeff = cfg["单台日均产能折算系数"] * shift / 2
        records.append((i, (), 0, shift, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0))
        for pid in ids:
            min_n = max(1, int(np.ceil(row["最低负载"] / p.at[pid, "负载"])))
            full_n = int(np.ceil(row["需求"] / (p.at[pid, "产能"] * coeff)))
            max_n = min(int(row["台数上限"]), max(min_n, full_n))
            if min_n > int(row["台数上限"]):
                continue
            needs_swap = p.at[pid, "续航"] < hours.at[station] / 2
            fit_score = float(matrix.loc[station, pid])
            for n in range(min_n, max_n + 1):
                combo = (pid,) * n
                pos = p.index.get_indexer(combo)
                chargers = int(np.ceil(n / cfg["充电桩配比"]))
                site_cost = cfg["单站配套改造费"] * (n > 0) + cfg["充电桩单价"] * chargers
                q = min(row["需求"], p["产能"].to_numpy()[pos].sum() * coeff)
                procurement = net.to_numpy()[pos].sum()
                annual_op = op[:3, pos].sum(axis=1)
                cash = procurement + site_cost + annual_op[0] + n * power
                lcc = base_lcc.to_numpy()[pos].sum() + site_cost + n * power * discount.sum()
                lcc5 = base_lcc5.to_numpy()[pos].sum() + site_cost + n * power * discount5.sum()
                records.append((
                    i, combo, n, shift, chargers, q, procurement, annual_op[0], cash,
                    annual_op[1] + n * power, annual_op[2] + n * power, lcc, site_cost,
                    n * power, gross.to_numpy()[pos].sum(), lcc5, n if needs_swap else 0, fit_score
                ))
    options = pd.DataFrame(records, columns=[
        "站序", "组合", "台数", "班数", "桩数", "覆盖", "设备净支出", "首年运维", "首年支出",
        "次年支出", "第三年支出", "寿命成本", "配套", "年电费", "设备原价", "五年寿命成本",
        "换电台数", "适配分"
    ])
    options["三年支出"] = options[["首年支出", "次年支出", "第三年支出"]].sum(axis=1)
    # 支配剪枝同时核对换电台数与适配分，避免误剪等价但不需换电或适配更高的方案。
    keep = []
    costcols = ["寿命成本", "五年寿命成本", "设备净支出", "首年运维", "首年支出", "次年支出", "第三年支出", "三年支出", "换电台数"]
    for _, g in options.groupby("站序", sort=True):
        vals = np.round(np.column_stack([-g["覆盖"], g[costcols], -g["适配分"]]), 9)
        for k, v in enumerate(vals):
            better = (vals <= v).all(axis=1)
            equal = (vals == v).all(axis=1)
            if not (better & ~equal).any() and not equal[:k].any():
                keep.append(g.index[k])
    return options.loc[keep].reset_index(drop=True)


options = build_options(set(p.index), 12)
groups = [g.index.to_numpy() for _, g in options.groupby("站序", sort=True)]
for g in groups:
    assert options.at[g[0], "台数"] == 0
stations = np.arange(len(s))
capacity = options.groupby("站序")["覆盖"].max().to_numpy()
scene_capacity = by_scene @ capacity
attainable_rate = scene_capacity / scene_demand
effective_floor = np.minimum(target, attainable_rate)
risk_ceiling = capacity[risk_mask].sum()
sid = options["站序"].to_numpy()
cov = options["覆盖"].to_numpy()
opt_y1 = options["首年支出"].to_numpy()
limits = np.array([net_limit, op_limit, year_budget, cfg["2028 年度额度"], cfg["2029 年度额度"], budget3])

# 诊断：2027 单年全 36 站 100% 覆盖的预算不可行性（衔接问题四滚动采购必要性）
full_rows = []
for i in range(len(s)):
    cand = options[(options["站序"] == i) & (options["覆盖"] >= demand[i] - 1e-6)]
    if len(cand) == 0:
        cand = options[options["站序"] == i].sort_values(["覆盖", "寿命成本"], ascending=[False, True])
    else:
        cand = cand.sort_values("寿命成本")
    full_rows.append(cand.iloc[0])
full_diag = pd.DataFrame(full_rows)
diag_100 = {
    "台数": int(full_diag["台数"].sum()),
    "覆盖率%": 100 * full_diag["覆盖"].sum() / demand.sum(),
    "设备净支出": float(full_diag["设备净支出"].sum()),
    "首年运维": float(full_diag["首年运维"].sum()),
    "首年支出": float(full_diag["首年支出"].sum()),
    "寿命成本": float(full_diag["寿命成本"].sum()),
}


def contributions(choices):
    site = choices["站序"].to_numpy()
    covered = choices["覆盖"].to_numpy()
    return np.column_stack([
        covered[:, None] * by_scene[:, site].T,
        covered * risk_mask[site],
        covered,
        choices[["设备净支出", "首年运维", "首年支出", "次年支出", "第三年支出", "三年支出"]],
    ])


values = contributions(options)
lcc = options["寿命成本"].to_numpy()
budget_cols = values[:, -len(limits):]


def gini_coeff(rates):
    rates = np.asarray(rates, dtype=float)
    mean = rates.mean()
    if mean <= 0:
        return 0.0
    return float(np.abs(rates[:, None] - rates[None, :]).mean() / (2 * mean))


def maximum_budget_coverage(choices):
    """在全部预算与高危优先约束下，用 MILP 求可达到的全市最大覆盖量。"""
    site_choice = np.eye(len(s))[choices["站序"].to_numpy()].T
    cmat = contributions(choices)
    # 要求高危达到可达上界，且七类场景均有基本保障；同时满足全部年度与三年预算上限
    lo = np.r_[np.ones(len(s)), np.zeros(len(scenes)), risk_ceiling, 0.0, np.full(len(limits), -np.inf)]
    hi = np.r_[np.ones(len(s)), np.full(len(scenes) + 2, np.inf), limits]
    matrix_all = csr_matrix(np.vstack([site_choice, cmat.T]))
    cons = LinearConstraint(matrix_all, lo, hi)
    objective = -choices["覆盖"].to_numpy() + 1e-8 * choices["寿命成本"].to_numpy()
    res = milp(objective, integrality=np.ones(len(choices)), bounds=Bounds(0, 1), constraints=cons,
               options={"mip_rel_gap": 0.0})
    if not res.success:
        raise RuntimeError(f"预算内最大覆盖求解失败：{res.message}")
    selected = np.flatnonzero(res.x > 0.5)
    return selected, float(choices.iloc[selected]["覆盖"].sum()), float(res.mip_gap)


def solve_milp_anchor(choices, cov_floor, scene_floor, risk_floor=1.0):
    """用 HiGHS MILP 精确求解给定全市/场景/高危覆盖门槛下的最小 6 年寿命成本锚点。"""
    site_choice = np.eye(len(s))[choices["站序"].to_numpy()].T
    cmat = contributions(choices)
    lo = np.r_[
        np.ones(len(s)),
        scene_floor * scene_demand,
        risk_floor * demand[risk_mask].sum(),
        cov_floor * demand.sum(),
        np.full(len(limits), -np.inf),
    ]
    hi = np.r_[np.ones(len(s)), np.full(len(scenes) + 2, np.inf), limits]
    matrix_all = csr_matrix(np.vstack([site_choice, cmat.T]))
    cons = LinearConstraint(matrix_all, lo, hi)
    res = milp(choices["寿命成本"].to_numpy(), integrality=np.ones(len(choices)),
               bounds=Bounds(0, 1), constraints=cons, options={"mip_rel_gap": 0.0})
    if not res.success:
        return None
    return np.flatnonzero(res.x > 0.5)


def repair(chrom):
    """预算可行性修复算子：超预算时优先撤回非高危站点中覆盖产出/首年支出比最低的站。"""
    chrom = chrom.copy()
    while True:
        use = budget_cols[chrom].sum(axis=0)
        if np.all(use <= limits + 1e-8):
            break
        active = np.flatnonzero([options.at[chrom[i], "台数"] > 0 for i in range(len(groups))])
        if len(active) == 0:
            break
        pool = active[~risk_mask[active]]
        if len(pool) == 0:
            pool = active
        ratios = cov[chrom[pool]] / np.maximum(opt_y1[chrom[pool]], 1e-6)
        drop_site = pool[int(np.argmin(ratios))]
        chrom[drop_site] = groups[drop_site][0]
    return chrom


def nsga2(seeds, seed=20261128, population=180, generations=220):
    """五目标 NSGA-II（含可行锚点种子与预算修复），搜索覆盖、人力、高危、成本、均衡前沿。"""
    rng = np.random.default_rng(seed)

    def random_population(n):
        ans = np.empty((n, len(groups)), dtype=int)
        for i, g in enumerate(groups):
            pick = rng.integers(len(g), size=n)
            ans[:, i] = g[pick]
            ans[rng.random(n) < 0.35, i] = g[0]
        return ans

    def evaluate(pop):
        selected = values[pop].sum(axis=1)
        covered = selected[:, len(scenes) + 1]
        site_cov = cov[pop]
        labor = (site_cov / demand * s["人力"].to_numpy()).sum(axis=1)
        scene_cov = site_cov @ by_scene.T
        scene_rates = scene_cov / scene_demand
        balance = np.std(scene_rates, axis=1)
        min_sc = np.min(scene_rates, axis=1)
        risk = site_cov[:, risk_mask].sum(axis=1)
        cost = lcc[pop].sum(axis=1)
        budget_use = selected[:, -len(limits):]
        violation = (np.maximum(budget_use - limits, 0) / limits).sum(axis=1)
        objectives = np.column_stack([
            -covered / demand.sum(),
            -labor / s["人力"].sum(),
            cost / budget3,
            balance,
            -risk / max(1, demand[risk_mask].sum()),
        ])
        return objectives, violation, covered, labor, risk, cost, balance, min_sc, scene_rates

    def rank_and_crowding(obj, viol):
        n = len(obj)
        feas = viol <= 1e-10
        fa, fb = feas[:, None], feas[None, :]
        va, vb = viol[:, None], viol[None, :]
        le = (obj[:, None, :] <= obj[None, :, :] + 1e-12).all(axis=2)
        lt = (obj[:, None, :] < obj[None, :, :] - 1e-12).any(axis=2)
        dom = (fa & ~fb) | (~fa & ~fb & (va < vb - 1e-12)) | (fa & fb & le & lt)
        np.fill_diagonal(dom, False)
        degree = dom.sum(axis=0).astype(int)
        rank = np.full(n, n, dtype=int)
        front = np.flatnonzero(degree == 0)
        k = 0
        fronts = []
        while len(front):
            rank[front] = k
            fronts.append(front)
            degree[front] = -1
            if (degree > 0).any():
                degree -= dom[front].sum(axis=0)
                front = np.flatnonzero(degree == 0)
            else:
                front = np.array([], dtype=int)
            k += 1
        crowd = np.zeros(n)
        for f in fronts:
            if len(f) <= 2:
                crowd[f] = np.inf
                continue
            for j in range(obj.shape[1]):
                order = f[np.argsort(obj[f, j], kind="mergesort")]
                crowd[order[[0, -1]]] = np.inf
                span = obj[order[-1], j] - obj[order[0], j]
                if span > 1e-12:
                    crowd[order[1:-1]] += (obj[order[2:], j] - obj[order[:-2], j]) / span
        return rank, crowd

    pop = random_population(population)
    for idx, ch in enumerate(seeds[:population]):
        pop[idx] = ch
    for idx in range(len(pop)):
        pop[idx] = repair(pop[idx])

    obj, viol, covered, labor, risk, cost, balance, min_sc, scene_rates = evaluate(pop)
    rank, crowd = rank_and_crowding(obj, viol)
    history = []

    arch_pop = np.empty((0, len(groups)), dtype=int)
    arch_obj = np.empty((0, 5), dtype=float)
    arch_cov = np.empty(0, dtype=float)
    arch_lab = np.empty(0, dtype=float)
    arch_risk = np.empty(0, dtype=float)
    arch_cost = np.empty(0, dtype=float)
    arch_bal = np.empty(0, dtype=float)
    arch_min_sc = np.empty(0, dtype=float)
    arch_sr = np.empty((0, len(scenes)), dtype=float)

    def update_archive(p_arr, o_arr, v_arr, cv_arr, lb_arr, rk_arr, cs_arr, bl_arr, ms_arr, sr_arr):
        nonlocal arch_pop, arch_obj, arch_cov, arch_lab, arch_risk, arch_cost, arch_bal, arch_min_sc, arch_sr
        feas = (v_arr <= 1e-10) & (cv_arr > 0)
        if not feas.any():
            return
        m_pop = np.vstack([arch_pop, p_arr[feas]]) if len(arch_pop) else p_arr[feas]
        m_obj = np.vstack([arch_obj, o_arr[feas]]) if len(arch_obj) else o_arr[feas]
        m_cov = np.r_[arch_cov, cv_arr[feas]]
        m_lab = np.r_[arch_lab, lb_arr[feas]]
        m_risk = np.r_[arch_risk, rk_arr[feas]]
        m_cost = np.r_[arch_cost, cs_arr[feas]]
        m_bal = np.r_[arch_bal, bl_arr[feas]]
        m_ms = np.r_[arch_min_sc, ms_arr[feas]]
        m_sr = np.vstack([arch_sr, sr_arr[feas]]) if len(arch_sr) else sr_arr[feas]
        _, uniq = np.unique(np.round(m_obj, 9), axis=0, return_index=True)
        uniq = np.sort(uniq)
        m_pop, m_obj, m_cov, m_lab, m_risk, m_cost, m_bal, m_ms, m_sr = (
            m_pop[uniq], m_obj[uniq], m_cov[uniq], m_lab[uniq], m_risk[uniq],
            m_cost[uniq], m_bal[uniq], m_ms[uniq], m_sr[uniq]
        )
        r_a, c_a = rank_and_crowding(m_obj, np.zeros(len(m_obj)))
        keep_idx_a = np.flatnonzero(r_a == 0)
        if len(keep_idx_a) > 260:
            adm_mask = (
                (m_ms[keep_idx_a] >= 0.45 - 1e-9)
                & (m_risk[keep_idx_a] >= demand[risk_mask].sum() - 1e-6)
                & (m_cov[keep_idx_a] >= 0.60 * demand.sum() - 1e-6)
            )
            adm_idx = keep_idx_a[adm_mask]
            other_idx = keep_idx_a[~adm_mask]
            rem = max(0, 260 - len(adm_idx))
            other_kept = other_idx[np.argsort(-c_a[other_idx], kind="mergesort")[:rem]]
            keep_idx_a = np.sort(np.r_[adm_idx, other_kept])
        arch_pop, arch_obj, arch_cov, arch_lab, arch_risk, arch_cost, arch_bal, arch_min_sc, arch_sr = (
            m_pop[keep_idx_a], m_obj[keep_idx_a], m_cov[keep_idx_a], m_lab[keep_idx_a], m_risk[keep_idx_a],
            m_cost[keep_idx_a], m_bal[keep_idx_a], m_ms[keep_idx_a], m_sr[keep_idx_a]
        )

    update_archive(pop, obj, viol, covered, labor, risk, cost, balance, min_sc, scene_rates)

    for gen in range(1, generations + 1):
        contestants = rng.integers(population, size=(population, 2))
        c0, c1 = contestants[:, 0], contestants[:, 1]
        win = np.where((rank[c0] < rank[c1]) | ((rank[c0] == rank[c1]) & (crowd[c0] >= crowd[c1])), c0, c1)
        parents = pop[win]
        mate = parents[rng.permutation(population)]
        child = np.where(rng.random(pop.shape) < 0.5, parents, mate)
        for i, g in enumerate(groups):
            mut = rng.random(population) < (1.5 / len(groups))
            if mut.any():
                child[mut, i] = g[rng.integers(len(g), size=mut.sum())]
        for idx in range(population):
            child[idx] = repair(child[idx])
        combined = np.vstack([pop, child])
        c_obj, c_viol, c_cov, c_lab, c_risk, c_cost, c_bal, c_min_sc, c_sr = evaluate(combined)
        c_rank, c_crowd = rank_and_crowding(c_obj, c_viol)
        keep_idx = np.lexsort((-c_crowd, c_rank))[:population]
        pop = combined[keep_idx]
        obj, viol = c_obj[keep_idx], c_viol[keep_idx]
        covered, labor, risk, cost, balance, min_sc, scene_rates = (
            c_cov[keep_idx], c_lab[keep_idx], c_risk[keep_idx], c_cost[keep_idx],
            c_bal[keep_idx], c_min_sc[keep_idx], c_sr[keep_idx]
        )
        rank, crowd = rank_and_crowding(obj, viol)
        update_archive(combined[c_rank == 0], c_obj[c_rank == 0], c_viol[c_rank == 0],
                       c_cov[c_rank == 0], c_lab[c_rank == 0], c_risk[c_rank == 0],
                       c_cost[c_rank == 0], c_bal[c_rank == 0], c_min_sc[c_rank == 0], c_sr[c_rank == 0])

        if len(arch_cov):
            sub = np.column_stack([
                (arch_cov.max() - arch_cov) / max(1e-9, arch_cov.max() - arch_cov.min()),
                (arch_lab.max() - arch_lab) / max(1e-9, arch_lab.max() - arch_lab.min()),
                (arch_risk.max() - arch_risk) / max(1e-9, arch_risk.max() - arch_risk.min()),
                (arch_cost - arch_cost.min()) / max(1e-9, arch_cost.max() - arch_cost.min()),
                (arch_bal - arch_bal.min()) / max(1e-9, arch_bal.max() - arch_bal.min()),
            ])
            min_dist = float(np.sqrt((sub ** 2).mean(axis=1)).min())
            max_cov_pct = float(100 * arch_cov.max() / demand.sum())
        else:
            min_dist, max_cov_pct = np.nan, 0.0
        history.append((gen, len(arch_cov), max_cov_pct, min_dist))

    ginis = np.array([gini_coeff(sr) for sr in arch_sr])
    frame = pd.DataFrame({
        "染色体": list(arch_pop),
        "覆盖": arch_cov,
        "覆盖率%": 100 * arch_cov / demand.sum(),
        "替代人力": arch_lab,
        "高危覆盖": arch_risk,
        "寿命成本": arch_cost,
        "场景差异": arch_bal,
        "基尼系数": ginis,
        "最低场景覆盖率": arch_min_sc,
    })
    frame = frame.sort_values(["覆盖", "寿命成本"], ascending=[False, True]).drop_duplicates(
        ["覆盖", "替代人力", "高危覆盖", "寿命成本", "场景差异"]
    )
    return frame.reset_index(drop=True), pd.DataFrame(history, columns=["代数", "前沿解数", "最高覆盖率%", "最小理想距离"])


def combo_text(combo):
    return "、".join(f"{k}×{n}" for k, n in sorted(Counter(combo).items())) or "—"


def station_details(g, name):
    t = s[["场景", "名称", "风险", "时段", "台数上限", "需求"]].join(
        g[["班数", "台数", "桩数", "覆盖", "设备净支出", "配套", "首年运维", "年电费", "首年支出", "寿命成本"]]
    )
    t.insert(0, "方案", name)
    t["产品及数量"] = g["组合"].map(combo_text)
    t["缺口"] = demand - g["覆盖"]
    t["可替代人力当量"] = (g["覆盖"] / demand) * s["人力"]
    t["服务时长(h)"] = hours
    t["半服务时长(h)"] = hours / 2
    runtimes, affected, counts = [], [], []
    for station, combo in g["组合"].items():
        types = Counter(combo)
        runtimes.append("、".join(f"{pid}：{p.at[pid, '续航']:g}h" for pid in sorted(types)) or "—")
        needs_swap = [pid for pid in combo if p.at[pid, "续航"] < hours.at[station] / 2]
        affected.append(combo_text(needs_swap))
        counts.append(len(needs_swap))
    t["型号续航"] = runtimes
    t["需增配换电型号及数量"] = affected
    t["需增配换电台数"] = counts
    return t.rename_axis("站点编号").reset_index()


max_plan, budget_capacity, max_gap = maximum_budget_coverage(options)
anchor_specs = [(0.60, 0.45), (0.65, 0.50), (0.70, 0.55), (0.75, 0.60), (0.78, 0.62), (0.80, 0.65), (0.83, 0.55), (0.85, 0.50)]
seeds = [np.array([g[0] for g in groups]), max_plan]
for cp, sp in anchor_specs:
    anchor = solve_milp_anchor(options, cp, sp, 1.0)
    if anchor is not None:
        seeds.append(anchor)

pareto, history = nsga2(seeds)
if len(pareto) < 3:
    raise RuntimeError("NSGA-II 未形成足够的非支配解，请增加种群或代数。")

admissible = pareto[
    (pareto["最低场景覆盖率"] >= 0.45 - 1e-9)
    & (pareto["高危覆盖"] >= demand[risk_mask].sum() - 1e-6)
    & (pareto["覆盖"] >= 0.60 * demand.sum() - 1e-6)
].copy()
if len(admissible) < 2:
    raise RuntimeError("满足基本准入条件的可行非支配解不足，请检查约束设置。")

benefit = ["覆盖", "替代人力", "高危覆盖"]
norm = pd.DataFrame(index=admissible.index)
for c in benefit:
    span = admissible[c].max() - admissible[c].min()
    norm[c] = (admissible[c].max() - admissible[c]) / (span if span else 1)
for c in ["寿命成本", "场景差异"]:
    span = admissible[c].max() - admissible[c].min()
    norm[c] = (admissible[c] - admissible[c].min()) / (span if span else 1)
admissible["理想距离"] = np.sqrt((norm ** 2).mean(axis=1))
pareto["理想距离"] = np.nan
pareto.loc[admissible.index, "理想距离"] = admissible["理想距离"]

cost_choice = int((admissible["覆盖"] / admissible["寿命成本"]).idxmax())
cost_cov = float(admissible.at[cost_choice, "覆盖"])
cost_lab = float(admissible.at[cost_choice, "替代人力"])
cost_bal = float(admissible.at[cost_choice, "场景差异"])
cost_gini = float(admissible.at[cost_choice, "基尼系数"])
rec_pool = admissible[
    (admissible["最低场景覆盖率"] >= 0.60 - 1e-9)
    & (admissible["覆盖"] > cost_cov + 1e-6)
    & (admissible["替代人力"] > cost_lab + 1e-6)
    & (admissible["场景差异"] < cost_bal - 1e-9)
    & (admissible["基尼系数"] < cost_gini - 1e-9)
]
if rec_pool.empty:
    rec_pool = admissible[
        (admissible["覆盖"] > cost_cov + 1e-6)
        & (admissible["替代人力"] > cost_lab + 1e-6)
        & (admissible["场景差异"] < cost_bal - 1e-9)
        & (admissible["基尼系数"] < cost_gini - 1e-9)
    ]
if rec_pool.empty:
    raise RuntimeError("无法在准入集合中选出在覆盖与均衡上优于成本效率型的折中方案。")
recommended = int(rec_pool["理想距离"].idxmin())

selected_plans = {
    "成本效率型": np.asarray(pareto.at[cost_choice, "染色体"], dtype=int),
    "推荐折中型": np.asarray(pareto.at[recommended, "染色体"], dtype=int),
    "覆盖优先型": max_plan,
}
solve_methods = {
    "成本效率型": "NSGA-II（含可行修复）",
    "推荐折中型": "NSGA-II（含可行修复）",
    "覆盖优先型": f"MILP 精确求解（间隙 {max_gap:.2%}）",
}

summary, details, scene_rows, hist, life_rows = [], [], [], [], []
for name, plan in selected_plans.items():
    assert len(plan) == len(s) and np.array_equal(options.iloc[plan]["站序"].to_numpy(), stations)
    assert (values[plan].sum(axis=0)[-len(limits):] <= limits + 1e-6).all()
    g = options.iloc[plan].set_axis(s.index)
    for sid_name, row_g in g.iterrows():
        combo = row_g["组合"]
        assert len(set(combo)) <= 1 and len(combo) <= s.at[sid_name, "台数上限"]
        if len(combo):
            pid_only = combo[0]
            assert elig_df.at[sid_name, pid_only]
            assert len(combo) * p.at[pid_only, "负载"] >= s.at[sid_name, "最低负载"] - 1e-6
    served = g["覆盖"].to_numpy()
    fraction = served / demand
    served_by_scene = by_scene @ served
    scene_rates = served_by_scene / scene_demand
    reachable_completion = served_by_scene / scene_capacity
    assert (scene_rates > 0).all()
    assert served[risk_mask].sum() >= demand[risk_mask].sum() - 1e-6
    summary.append({
        "方案": name,
        "求解方法": solve_methods[name],
        "台数": int(g["台数"].sum()),
        "投放站数": int(g["台数"].gt(0).sum()),
        "充电桩": int(g["桩数"].sum()),
        "任务覆盖": served.sum(),
        "覆盖率%": served.sum() / demand.sum() * 100,
        "物理上界完成率%": served.sum() / capacity.sum() * 100,
        "场景覆盖率标准差pp": scene_rates.std() * 100,
        "场景覆盖率基尼系数": gini_coeff(scene_rates),
        "最低场景覆盖率%": scene_rates.min() * 100,
        "可替代人力当量": fraction @ s["人力"],
        "高危覆盖率%": served[risk_mask].sum() / demand[risk_mask].sum() * 100,
        **{c: g[c].sum() for c in ["设备原价", "设备净支出", "配套", "首年运维", "年电费", "首年支出", "次年支出", "第三年支出", "三年支出", "寿命成本"]},
    })
    lcc5_sum = float(g["五年寿命成本"].sum())
    lcc6_sum = float(g["寿命成本"].sum())
    life_rows.append({
        "方案": name, "五年寿命成本": lcc5_sum, "六年寿命成本": lcc6_sum,
        "六年较五年增加": lcc6_sum - lcc5_sum, "增幅%": 100 * (lcc6_sum - lcc5_sum) / lcc5_sum,
    })
    counts = Counter(pid for combo in g["组合"] for pid in combo)
    for pid, n in sorted(counts.items()):
        hist.append([name, pid, p.at[pid, "型号"], p.at[pid, "机型"], p.at[pid, "厂商"], n, net[pid] * n])
    details.append(station_details(g, name))
    for c, total, possible, taken in zip(scenes, scene_demand, by_scene @ capacity, served_by_scene):
        scene_rows.append([name, c, total, possible, taken, 100 * taken / total, max(0, target * total - taken)])

summary = pd.DataFrame(summary).set_index("方案")
# 核心约束断言：推荐折中型在覆盖、替代人力与场景均衡度上均严格优于成本效率型
assert summary.at["推荐折中型", "任务覆盖"] > summary.at["成本效率型", "任务覆盖"]
assert summary.at["推荐折中型", "可替代人力当量"] > summary.at["成本效率型", "可替代人力当量"]
assert summary.at["推荐折中型", "场景覆盖率标准差pp"] < summary.at["成本效率型", "场景覆盖率标准差pp"]
assert summary.at["推荐折中型", "场景覆盖率基尼系数"] < summary.at["成本效率型", "场景覆盖率基尼系数"]

details = pd.concat(details, ignore_index=True)
coverage = pd.DataFrame(scene_rows, columns=["方案", "场景", "需求", "供给上界", "覆盖", "覆盖率%", "距85%缺口"])
mix = pd.DataFrame(hist, columns=["方案", "产品编号", "型号", "机型", "厂商", "台数", "设备净支出"])
life_compare = pd.DataFrame(life_rows).set_index("方案")
details.to_csv(OUT / "三套方案逐站采购.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
print(summary.T.to_string())
print(mix.to_string(index=False))
print(coverage.to_string(index=False))

rec = summary.loc["推荐折中型"]
cost_eff = summary.loc["成本效率型"]
max_row = summary.loc["覆盖优先型"]
station_table = details[details["方案"] == "推荐折中型"].set_index("站点编号")
swap_list = station_table.loc[station_table["需增配换电台数"] > 0,
    ["场景", "名称", "风险", "时段", "服务时长(h)", "半服务时长(h)", "型号续航", "需增配换电型号及数量", "需增配换电台数"]]
swap_list.to_csv(OUT / "推荐方案换电清单.csv", encoding="utf-8-sig")
swap_count = int(swap_list["需增配换电台数"].sum())

# 推荐方案厂商集中度统计
rec_mix = mix[mix["方案"] == "推荐折中型"]
vendor_conc = rec_mix.groupby("厂商").agg(
    产品编号=("产品编号", lambda v: "、".join(v)),
    台数=("台数", "sum"),
    设备净支出=("设备净支出", "sum"),
).sort_values("台数", ascending=False)
vendor_conc["台数占比%"] = 100 * vendor_conc["台数"] / rec["台数"]
vendor_conc["净采购占比%"] = 100 * vendor_conc["设备净支出"] / rec["设备净支出"]

scene_table = coverage.pivot(index="场景", columns="方案", values="覆盖率%").reindex(index=scenes, columns=summary.index)
scene_table.insert(0, "总任务量", scene_demand)
scene_table.insert(1, "物理上界%", 100 * attainable_rate)
scene_table.insert(2, "有效考核线%", 100 * effective_floor)
scene_table["距85%不可达缺口"] = np.maximum(0, target * scene_demand - scene_capacity)
mix_table = mix.pivot_table(index=["产品编号", "型号", "机型"], columns="方案", values="台数", fill_value=0).reindex(columns=summary.index)
cash = summary[["设备原价", "设备净支出", "配套", "首年运维", "年电费", "首年支出", "次年支出", "第三年支出", "三年支出", "寿命成本"]].T
pareto_report = admissible.drop(columns="染色体").sort_values("理想距离").head(20).copy()
pareto_report["场景差异(pp)"] = pareto_report.pop("场景差异") * 100
pareto_report["最低场景覆盖率(%)"] = pareto_report.pop("最低场景覆盖率") * 100
pareto_report = pareto_report[
    ["覆盖", "覆盖率%", "替代人力", "高危覆盖", "寿命成本", "场景差异(pp)", "基尼系数", "最低场景覆盖率(%)", "理想距离"]
]

# 绘图：导出 4 张 300 dpi 独立 PNG 至 论文/图片/
FIG_DIR = OUT.parent / "论文" / "图片"
for font in ["Hiragino Sans GB", "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]:
    if font in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = font
        break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False, "font.size": 11})


def save_fig(fig, filename):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / filename, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 图 1：Pareto 前沿权衡图（寿命成本 vs 全市覆盖率）
fig, ax = plt.subplots(figsize=(8.6, 4.6), layout="constrained")
sc = ax.scatter(
    pareto["寿命成本"], pareto["覆盖率%"],
    c=pareto["场景差异"] * 100, cmap="viridis_r", s=44, alpha=0.82, edgecolors="#243a40", linewidths=0.4,
    label="NSGA-II 非支配解",
)
cbar = fig.colorbar(sc, ax=ax, pad=0.02)
cbar.set_label("场景覆盖率标准差 (pp)")
rep_styles = [
    ("成本效率型", cost_eff, "#428267", "s", (-150, 26)),
    ("推荐折中型", rec, "#176985", "*", (-35, -62)),
    ("覆盖优先型", max_row, "#b65f34", "^", (-155, 22)),
]
for label, row_s, col_c, mk, ofs in rep_styles:
    ax.scatter(row_s["寿命成本"], row_s["覆盖率%"], color=col_c, marker=mk, s=190 if mk == "*" else 110,
               edgecolors="black", linewidths=0.8, zorder=5, label=label)
    ax.annotate(
        f"{label}\n({row_s['寿命成本']:,.0f}万, {row_s['覆盖率%']:.1f}%)",
        (row_s["寿命成本"], row_s["覆盖率%"]),
        xytext=ofs, textcoords="offset points", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col_c, lw=0.9, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=col_c, lw=1.0),
        zorder=6,
    )
ax.set(xlabel="六年全周期寿命成本现值（万元）", ylabel="全市任务覆盖率（%）", ylim=(-3, 98))
ax.grid(alpha=0.18)
ax.legend(frameon=False, loc="lower right", fontsize=9)
save_fig(fig, "图3_1_Pareto前沿与代表方案.png")

# 图 2：三套方案七类场景覆盖率分组柱状图
fig, ax = plt.subplots(figsize=(9.6, 4.4), layout="constrained")
x_pos = np.arange(len(scenes))
w_bar = 0.25
plan_colors = ["#428267", "#176985", "#b65f34"]
for idx_p, (pname, pcol) in enumerate(zip(summary.index, plan_colors)):
    vals_p = scene_table[pname].to_numpy()
    bars = ax.bar(x_pos + (idx_p - 1) * w_bar, vals_p, width=w_bar, color=pcol, label=pname)
    for b in bars:
        h_v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h_v + 1.2, f"{h_v:.0f}", ha="center", va="bottom", fontsize=7.5)
ax.axhline(85, color="#8a3c20", linestyle="--", linewidth=1.1, label="85% 场景软约束线")
ax.set_xticks(x_pos)
ax.set_xticklabels(scenes)
ax.set(ylabel="任务覆盖率（%）", ylim=(0, 114))
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.11), fontsize=9)
ax.grid(axis="y", alpha=0.18)
save_fig(fig, "图3_2_三套方案七类场景覆盖率.png")

# 图 3：NSGA-II 迭代收敛曲线
fig, ax1 = plt.subplots(figsize=(8.6, 4.0), layout="constrained")
l1, = ax1.plot(history["代数"], history["最高覆盖率%"], color="#176985", linewidth=1.8, label="前沿最高覆盖率 (%)")
ax1.set(xlabel="迭代代数", ylabel="前沿最高覆盖率（%）")
ax1.grid(alpha=0.18)
ax2 = ax1.twinx()
ax2.spines["top"].set_visible(False)
l2, = ax2.plot(history["代数"], history["前沿解数"], color="#b65f34", linestyle="--", linewidth=1.5, label="非支配解数量")
ax2.set_ylabel("非支配解数量（个）")
ax1.legend([l1, l2], [l1.get_label(), l2.get_label()], frameon=False, loc="lower right", fontsize=9)
save_fig(fig, "图3_3_NSGA2迭代收敛曲线.png")

# 图 4：H 市 36 站点空间部署示意图（推荐折中型）
scene_palette = {
    "工业巡检": "#176985",
    "酒店商超服务": "#d08c3a",
    "养老陪护": "#428267",
    "医疗辅助": "#6e5a9e",
    "政务接待": "#e07a9b",
    "应急救援": "#c0392b",
    "科普教育": "#8b6f47",
}
fig, ax = plt.subplots(figsize=(9.2, 5.4), layout="constrained")
for sc_name, sc_color in scene_palette.items():
    sub_idx = s.index[s["场景"] == sc_name]
    dep_idx = [sid_i for sid_i in sub_idx if station_table.at[sid_i, "台数"] > 0]
    def_idx = [sid_i for sid_i in sub_idx if station_table.at[sid_i, "台数"] == 0]
    if dep_idx:
        sizes_d = 45 + 38 * station_table.loc[dep_idx, "台数"].to_numpy()
        ax.scatter(
            s.loc[dep_idx, "经度"], s.loc[dep_idx, "纬度"],
            s=sizes_d, color=sc_color, alpha=0.86, edgecolors="#1c2f33", linewidths=0.7, zorder=3,
        )
    if def_idx:
        ax.scatter(
            s.loc[def_idx, "经度"], s.loc[def_idx, "纬度"],
            s=62, facecolors="none", edgecolors=sc_color, linewidths=1.4, linestyle="--", zorder=2,
        )
    ax.scatter([], [], s=68, color=sc_color, edgecolors="#1c2f33", linewidths=0.6, label=sc_name)
hi_idx = s.index[risk_mask]
ax.scatter(
    s.loc[hi_idx, "经度"], s.loc[hi_idx, "纬度"],
    s=220, marker="*", facecolors="none", edgecolors="#9c1c1c", linewidths=1.1, zorder=4, label="R4/R5 高危站（100% 覆盖）",
)
ax.scatter([], [], s=62, facecolors="none", edgecolors="#4d5d61", linewidths=1.4, linestyle="--", label="延后站点（2028–2029 补齐）")
ax.scatter([114.3055], [30.5934], marker="P", s=95, color="#222222", zorder=5, label="H 市中心参考点")
for sid_i in hi_idx:
    n_u = int(station_table.at[sid_i, "台数"])
    ax.annotate(f"{sid_i}({n_u}台)", (s.at[sid_i, "经度"], s.at[sid_i, "纬度"]),
                xytext=(6, 4), textcoords="offset points", fontsize=8, color="#821818", fontweight="bold")
deferred_offsets = {
    "S001": (-10, 8), "S002": (6, 2), "S005": (-56, 2), "S012": (-50, 2),
    "S016": (6, 4), "S021": (6, -9), "S024": (6, -8), "S026": (-46, 5), "S030": (-48, -9),
}
for sid_i in s.index[station_table["台数"] == 0]:
    ax.annotate(f"{sid_i}(延后)", (s.at[sid_i, "经度"], s.at[sid_i, "纬度"]),
                xytext=deferred_offsets.get(sid_i, (5, -8)), textcoords="offset points", fontsize=7.5, color="#4d5d61")
ax.set(xlabel="经度（°E）", ylabel="纬度（°N）")
ax.grid(alpha=0.18)
ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.3)
save_fig(fig, "图3_4_H市36站点空间部署示意图.png")

print("2027 全覆盖最小需求诊断:", diag_100)
print(vendor_conc.to_string(), life_compare.to_string(), swap_list.to_string(), sep="\n\n")
