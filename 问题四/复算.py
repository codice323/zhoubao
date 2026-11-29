# 本程序及代码是在AI工具辅助下完成的。
# AI工具名称:OpenAI Codex / Antigravity,版本/型号:Codex / Gemini（云端版本未公开）,开发机构/公司:OpenAI / Google,版本发布日期:未公开（使用日期:2026-11-27—2026-11-29）
# 说明：数学模型、约束定义与参数口径由参赛队独立设计与核验，AI 工具仅用于代码调试、断言检查与绘图辅助。
"""python 复算.py [附件.xlsx]。依赖 numpy、pandas、scipy、openpyxl、matplotlib。"""
from dataclasses import dataclass
import os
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

out = Path(__file__).resolve().parent
book = Path(sys.argv[1]) if len(sys.argv) > 1 else default_book(out.parent)
p, _, m, h = [pd.read_excel(book, sheet_name=i, header=1, index_col=0) for i in range(1, 5)]
s = read_sites(book)
p.columns = ["型号", "机型", "厂商", "自由度", "负载", "速度", "续航", "误差", "感知", "泛化", "IP", "防爆", "单价", "运维", "质保", "TRL", "产能"]
p = apply_product_corrections(p)
cfg = pd.read_excel(book, sheet_name=5, header=1).set_index("参数名称")["取值"]
validate_workbook(p, s, m, h, cfg)
elig_df = site_technical_eligibility(p, s, m, h, ip_col="IP", err_col="误差", include_r4_chem=True)
s = s.rename(columns={
    "任务量": "需求", "台数上限": "台数", "最低负载": "负载", "最低自由度": "自由度",
    "最低续航": "续航", "最大误差": "误差", "最低泛化": "泛化", "最低适配": "适配", "接受机型": "机型"
})

years = (2027, 2028, 2029)
prices = np.array([cfg[f"技术降价系数（{y}）"] for y in years])
subsidies = np.array([cfg[f"{y} 年购置补贴比例"] for y in years])
budgets = np.array([cfg[f"{y} 年度额度"] for y in years])
wages = np.array([1, cfg["人力成本上涨系数（2028）"], cfg["人力成本上涨系数（2029）"]])
rate, life = cfg["折现率"], int(cfg["设备设计寿命"])
disc = (1 + rate) ** (-np.arange(1, life + 1, dtype=float))
disc5 = (1 + rate) ** (-np.arange(1, 6, dtype=float))
op = np.array([p["运维"] * cfg["运维成本年增系数"] ** a * (1 - cfg["质保期内运维减免"] * (p["质保"] > a)) for a in range(life)])
I, J = len(s), len(p)
site_cap = s["台数"].to_numpy(dtype=int)
scene = s["场景"].to_numpy()
scenes_unique = list(pd.unique(scene))
risky = s["风险"].isin(["R4", "R5"]).to_numpy()

hours = s["时段"].map(service_hours).to_numpy()
shifts = s["时段"].map(shift_multiplier).to_numpy()
unitcap = np.outer(shifts / 2, p["产能"]) * cfg["单台日均产能折算系数"]
energy = shifts / 2 * cfg["单台日均能耗"] * 365 * cfg["电价"] / 10000
needs_swap_mat = p["续航"].to_numpy()[None, :] < (hours[:, None] / 2)
eligible = elig_df.loc[s.index, p.index].to_numpy(dtype=bool)
assert (I, J) == (36, 48)
pile_size = int(cfg["充电桩配比"])
pile_price, site_fee = cfg["充电桩单价"], cfg["单站配套改造费"]
qbase = s["需求"].to_numpy()


@dataclass(frozen=True)
class Case:
    name: str
    price: float = 1
    tech: bool = True
    taper: bool = True
    load: tuple = (1, 1, 1)


def inputs(case):
    gross = (prices if case.tech else np.ones(3))[:, None] * p["单价"].to_numpy() * case.price
    sub = (subsidies if case.taper else np.repeat(subsidies[0], 3))[:, None]
    net = gross - np.minimum(gross * sub, cfg["单台补贴上限"])
    demand = np.outer(case.load, qbase)
    return gross, net, demand


def ceilings(demand, lock=None, locked_years=2):
    best = np.where(eligible, unitcap, 0).max(axis=1)
    upper = np.minimum(demand, site_cap * best)
    if lock is not None:
        old = lock[:locked_years].sum(axis=0)
        installed_j = np.argmax(old, axis=1)
        has_old = old.sum(axis=1) > 0
        # 单站单型号下，已投放站点只能沿用原型号扩充至上限
        site_best = np.where(has_old, unitcap[np.arange(I), installed_j], best)
        upper[locked_years:] = np.minimum(demand[locked_years:], site_cap * site_best)
    return upper


def optimize(case, lock=None, locked_years=2, eval_life=life):
    gross, net, demand = inputs(case)
    ceiling = ceilings(demand, lock, locked_years)
    d_vec = (1 + rate) ** (-np.arange(1, eval_life + 1, dtype=float))
    op_mat = op[:eval_life]
    bounds_lo, bounds_hi, ints, obj = [], [], [], []

    def var(low, up, integer=0, cost=0):
        k = len(obj)
        bounds_lo.append(low)
        bounds_hi.append(up)
        ints.append(integer)
        obj.append(cost)
        return k

    # 同站按可用产能、单机额定负载及全年度成本删除严格被支配的型号；在役型号始终保留。
    allowed = eligible.copy()
    min_n = np.zeros((I, J), dtype=int)
    ub = np.zeros((I, J), dtype=int)
    load_arr = p["负载"].to_numpy()
    for i in range(I):
        js = np.flatnonzero(eligible[i])
        for j in js:
            mn = max(1, int(np.ceil(s.iloc[i]["负载"] / load_arr[j])))
            fn = int(np.ceil(demand[:, i].max() / unitcap[i, j]))
            if mn > site_cap[i] and (lock is None or lock[:locked_years, i, j].sum() == 0):
                allowed[i, j] = False
            else:
                min_n[i, j] = mn
                ub[i, j] = min(site_cap[i], max(mn, fn))
        js = np.flatnonzero(allowed[i])
        clipped = np.minimum(unitcap[i], demand[:, i].max())
        properties = np.column_stack([
            -clipped,
            -load_arr,
            net.T,
            (net - gross * cfg["残值率"] * d_vec[-1] + d_vec @ op_mat).T,
            op_mat.T,
        ])
        for j in js:
            if lock is not None and lock[:locked_years, i, j].sum() > 0:
                continue
            diff = properties[js] - properties[j]
            if ((diff <= 1e-10).all(axis=1) & (diff < -1e-10).any(axis=1)).any():
                allowed[i, j] = False

    rows, lower, upper = [], [], []

    def row(values, lo=-np.inf, hi=np.inf):
        rows.append(values)
        lower.append(lo)
        upper.append(hi)

    x, y, q, act, pile = {}, {}, {}, {}, {}
    cash = [{} for _ in years]
    purchases = [{} for _ in years]
    om0 = {}

    # 单站单型号二元选型变量，与问题三完全一致
    for i in range(I):
        js = np.flatnonzero(allowed[i])
        for j in js:
            locked_j = lock is not None and lock[:locked_years, i, j].sum() > 0
            y[i, j] = var(1 if locked_j else 0, 1, 1, 0.0)
        row({y[i, j]: 1 for j in js}, hi=1)

    for t in range(3):
        d0 = (1 + rate) ** -t
        for i in range(I):
            js = np.flatnonzero(allowed[i])
            s_ub = max((int(ub[i, j]) for j in js), default=0)
            for j in js:
                low, up = 0, int(ub[i, j])
                if lock is not None and t < locked_years:
                    low = up = int(lock[t, i, j])
                cost = net[t, j] + d_vec @ (op_mat[:, j] + energy[i]) - gross[t, j] * cfg["残值率"] * d_vec[-1]
                k = x[t, i, j] = var(low, up, 1, cost * d0)
                purchases[t][k] = net[t, j]
                for u in range(t, 3):
                    cash[u][k] = (net[t, j] if t == u else 0) + op_mat[u - t, j] + energy[i]
                if t == 0:
                    om0[k] = op_mat[0, j]
            # 累计配套：目标与预算仅收本年相对上年的增量
            future_discount = (1 + rate) ** -(t + 1) if t < 2 else 0
            a = act[t, i] = var(0, 1, 1, site_fee * (d0 - future_discount))
            b = pile[t, i] = var(0, int(np.ceil(s_ub / pile_size)), 1, pile_price * (d0 - future_discount))
            for k, c in ((a, site_fee), (b, pile_price)):
                cash[t][k] = c
                if t < 2:
                    cash[t + 1][k] = -c
            v = q[t, i] = var(0, demand[t, i])
            stock = {x[u, i, j]: 1 for j in js for u in range(t + 1)}
            row({**stock, a: -s_ub}, hi=0)
            row({**stock, a: -1}, lo=0)
            row({**{x[u, i, j]: load_arr[j] for j in js for u in range(t + 1)}, a: -s.iloc[i]["负载"]}, lo=0)
            row({**stock, b: -pile_size}, lo=1 - pile_size, hi=0)
            row({**{x[u, i, j]: -unitcap[i, j] for j in js for u in range(t + 1)}, v: 1}, hi=0)
            if t == 2:
                for j in js:
                    row({**{x[u, i, j]: 1 for u in range(3)}, y[i, j]: -int(ub[i, j])}, hi=0)

        # 三阶段滚动覆盖约束（全部经物理可达上限截断）
        row({q[t, i]: 1 for i in np.flatnonzero(risky)}, lo=ceiling[t, risky].sum())
        if t == 0:
            row({q[0, i]: 1 for i in range(I)}, lo=min(0.65 * demand[0].sum(), ceiling[0].sum()))
            for c in scenes_unique:
                ii = np.flatnonzero(scene == c)
                row({q[0, i]: 1 for i in ii}, lo=min(0.50 * demand[0, ii].sum(), ceiling[0, ii].sum()))
        elif t == 1:
            for c in scenes_unique:
                ii = np.flatnonzero(scene == c)
                row({q[1, i]: 1 for i in ii}, lo=min(cfg["场景覆盖率下限"] * demand[1, ii].sum(), ceiling[1, ii].sum()))
        else:
            row({q[2, i]: 1 for i in range(I)}, lo=ceiling[2].sum())

        row(cash[t], hi=budgets[t])
        row(purchases[t], hi=budgets[t] * cfg["采购支出占比上限"])

    row(om0, hi=cfg["首年运维预算上限"])
    row({k: sum(a.get(k, 0) for a in cash) for k in set().union(*cash)}, hi=cfg["专项资金总额"])

    rr, cc, dd = [], [], []
    for idx, items in enumerate(rows):
        for k, v in items.items():
            rr.append(idx)
            cc.append(k)
            dd.append(v)
    mat = csr_matrix((dd, (rr, cc)), shape=(len(rows), len(obj)))
    constraints = [LinearConstraint(mat, lower, upper)]

    def solve(objective):
        for presolve in (True, False):
            result = milp(
                objective, integrality=ints, bounds=Bounds(bounds_lo, bounds_hi),
                constraints=constraints, options={"mip_rel_gap": 1e-4, "time_limit": 30, "presolve": presolve}
            )
            if result.status != 2:
                break
        if not result.success:
            raise RuntimeError(f"{case.name}：{result.message}")
        return result

    cheapest = solve(obj)
    plan = np.zeros((3, I, J), dtype=int)
    for key, k in x.items():
        plan[key] = round(cheapest.x[k])
    if lock is not None:
        assert np.array_equal(plan[:locked_years], lock[:locked_years])
    return plan, float(cheapest.mip_gap)


def ledger(case, plan, eval_life=life, check_budgets=True):
    gross, net, demand = inputs(case)
    stocks = np.cumsum(plan, axis=0)
    totals = stocks.sum(axis=2)
    assert (plan >= 0).all() and not plan[:, ~eligible].any() and (totals <= site_cap).all()
    assert ((stocks > 0).sum(axis=2) <= 1).all()
    active = totals > 0
    assert (((stocks * p["负载"].to_numpy()).sum(axis=2) + 1e-6 >= s["负载"].to_numpy()) | ~active).all()
    served = np.minimum(demand, (stocks * unitcap).sum(axis=2))
    d_vec = (1 + rate) ** (-np.arange(1, eval_life + 1, dtype=float))
    op_mat = op[:eval_life]
    cash, details, scenes = [], [], []
    previous_infra = np.zeros(I)
    pv, pv5, labor_pv = 0.0, 0.0, 0.0
    for t, y_yr in enumerate(years):
        additions = plan[t]
        qty = additions.sum(axis=0)
        sites = totals[t] > 0
        chargers = (totals[t] + pile_size - 1) // pile_size
        swap_units = (stocks[t] * needs_swap_mat).sum(axis=1)
        current_infra = sites * site_fee + chargers * pile_price
        infra = current_infra - previous_infra
        previous_infra = current_infra
        buy = net[t] @ qty
        maint = sum(plan[u].sum(axis=0) @ op[t - u] for u in range(t + 1))
        power = totals[t] @ energy
        annual = buy + infra.sum() + maint + power
        if check_budgets:
            assert annual <= budgets[t] + 1e-5 and buy <= budgets[t] * cfg["采购支出占比上限"] + 1e-5
            assert t or maint <= cfg["首年运维预算上限"] + 1e-5
        pv += (
            buy + infra.sum() + d_vec @ op_mat @ qty + d_vec.sum() * (additions.sum(axis=1) @ energy)
            - gross[t] @ qty * cfg["残值率"] * d_vec[-1]
        ) / (1 + rate) ** t
        pv5 += (
            buy + infra.sum() + disc5 @ op[:5] @ qty + disc5.sum() * (additions.sum(axis=1) @ energy)
            - gross[t] @ qty * cfg["残值率"] * disc5[-1]
        ) / (1 + rate) ** t
        labor = (served[t] / demand[t]) @ (s["人工成本"].to_numpy() * wages[t])
        labor_pv += labor / (1 + rate) ** (t + 1)
        cash.append([
            case.name, y_yr, int(qty.sum()), int(totals[t].sum()), int(sites.sum()), int(chargers.sum()),
            int(swap_units.sum()), demand[t].sum(), served[t].sum(), 100 * served[t].sum() / demand[t].sum(),
            gross[t] @ qty - buy, buy, infra.sum(), maint, power, annual, labor,
        ])
        for i, sid in enumerate(s.index):
            def mix(counts):
                return "、".join(f"{p.index[j]}×{counts[j]}" for j in np.flatnonzero(counts)) or "—"
            details.append([
                case.name, y_yr, sid, scene[i], s.iloc[i]["名称"], mix(additions[i]), mix(stocks[t, i]),
                int(additions[i].sum()), int(totals[t, i]), int(chargers[i]), int(swap_units[i]),
                demand[t, i], served[t, i], demand[t, i] - served[t, i],
            ])
        for c in scenes_unique:
            mask = scene == c
            ds = demand[t, mask].sum()
            qs = served[t, mask].sum()
            scenes.append([case.name, y_yr, c, ds, qs, qs / ds * 100, max(0, cfg["场景覆盖率下限"] * ds - qs)])
    annual = pd.DataFrame(cash, columns=[
        "情景", "年度", "新增台数", "在役台数", "投放站数", "累计充电桩", "需增配换电台数",
        "需求", "覆盖单/日", "覆盖率%", "补贴", "设备净支出", "新增配套", "运维", "电费",
        "年度支出", "人工成本替代上界"
    ])
    if check_budgets:
        assert annual["年度支出"].sum() <= cfg["专项资金总额"] + 1e-4
    summary = {
        "情景": case.name,
        "逐年新增": "/".join(annual["新增台数"].astype(str)),
        "期末台数": int(totals[-1].sum()),
        "期末覆盖率%": float(annual.iloc[-1]["覆盖率%"]),
        "期末缺口": float((demand[-1] - served[-1]).sum()),
        "三年支出": float(annual["年度支出"].sum()),
        "寿命成本现值": float(pv),
        "五年寿命成本现值": float(pv5),
        "三年人工替代额现值上界": float(labor_pv),
        "期末换电台数": int(annual.iloc[-1]["需增配换电台数"]),
    }
    return annual, summary, details, scenes


def build_2027_immediate_reference():
    """测算 2027 年初一次性购齐全部 36 站 100% 覆盖的最低成本方案（不受年度预算上限截断）。"""
    gross, net, _ = inputs(base)
    plan = np.zeros((3, I, J), dtype=int)
    load_arr = p["负载"].to_numpy()
    for i in range(I):
        best_opt = None
        for j in np.flatnonzero(eligible[i]):
            mn = max(1, int(np.ceil(s.iloc[i]["负载"] / load_arr[j])))
            fn = int(np.ceil(qbase[i] / unitcap[i, j]))
            n = max(mn, fn)
            if n > site_cap[i]:
                continue
            ch = (n + pile_size - 1) // pile_size
            scost = site_fee + ch * pile_price
            lcc_v = n * (net[0, j] + disc @ (op[:, j] + energy[i]) - gross[0, j] * cfg["残值率"] * disc[-1]) + scost
            if best_opt is None or lcc_v < best_opt[0]:
                best_opt = (lcc_v, j, n)
        plan[0, i, best_opt[1]] = best_opt[2]
    im_annual, im_sum, _, _ = ledger(base, plan, check_budgets=False)
    return im_annual, im_sum


base = Case("基准滚动")
cases = [
    base,
    Case("单价−15%", 0.85),
    Case("单价+15%", 1.15),
    Case("无技术降价", tech=False),
    Case("补贴维持30%", taper=False),
    Case("价格补贴均冻结", tech=False, taper=False),
    Case("任务量−20%", load=(0.8,) * 3),
    Case("任务量+20%", load=(1.2,) * 3),
    Case("单价+15%且任务+20%", price=1.15, load=(1.2,) * 3),
    Case("2029任务−20%", load=(1, 1, 0.8)),
    Case("2029任务+20%", load=(1, 1, 1.2)),
]
case_index_env = os.environ.get("Q4_CASE_INDEX")
combine_cached = os.environ.get("Q4_COMBINE_CACHED") == "1"
case_cache = out.parent / ".tmp" / "q4_case_cache"
case_cache.mkdir(parents=True, exist_ok=True)
if case_index_env is not None and not combine_cached:
    selected_index = int(case_index_env)
    if selected_index < 0 or selected_index >= len(cases):
        raise ValueError(f"Q4_CASE_INDEX 必须在 0—{len(cases)-1} 之间")
    indexed_cases = [(selected_index, cases[selected_index])]
else:
    indexed_cases = list(enumerate(cases))
outputs, detail_rows, scene_rows, ledgers, plans = [], [], [], [], {}
for case_index, case in indexed_cases:
    cache_file = case_cache / f"case_{case_index:02d}.npz"
    if combine_cached:
        if not cache_file.exists():
            raise FileNotFoundError(f"缺少分情景缓存：{cache_file}")
        cached = np.load(cache_file)
        a, gap = cached["plan"], float(cached["gap"])
    else:
        if case.name.startswith("2029"):
            if base.name in plans:
                lock = plans[base.name]
            else:
                base_cache = np.load(case_cache / "case_00.npz")
                lock = base_cache["plan"]
        else:
            lock = None
        a, gap = optimize(case, lock)
        np.savez_compressed(cache_file, plan=a, gap=np.array(gap))
    plans[case.name] = a
    annual, result, rows, scenes = ledger(case, a)
    result["求解间隙%"] = 100 * gap
    outputs.append(result)
    detail_rows.extend(rows)
    scene_rows.extend(scenes)
    ledgers.append(annual)
    print(result, flush=True)

if case_index_env is not None and not combine_cached:
    print(f"已写入分情景缓存：{case_cache / f'case_{int(case_index_env):02d}.npz'}", flush=True)
    raise SystemExit(0)

annual = pd.concat(ledgers, ignore_index=True)
summary = pd.DataFrame(outputs).set_index("情景")
summary["较基准支出变化"] = summary["三年支出"] - summary.at[base.name, "三年支出"]
details = pd.DataFrame(detail_rows, columns=[
    "情景", "年度", "站点", "场景", "名称", "新增型号及台数", "在役型号及台数",
    "新增台数", "在役台数", "累计充电桩", "需增配换电台数", "需求", "已覆盖", "缺口"
])
annual.to_csv(out / "年度采购与预算.csv", index=False, float_format="%.6f", encoding="utf-8-sig")
details.to_csv(out / "逐站滚动采购.csv", index=False, float_format="%.6f", encoding="utf-8-sig")

baseline = annual[annual["情景"] == base.name].set_index("年度")
im_annual, im_summary = build_2027_immediate_reference()
im_y1_net = float(im_annual.iloc[0]["设备净支出"])
im_y1_spend = float(im_annual.iloc[0]["年度支出"])
procurement_compare = pd.DataFrame([
    [
        "三年滚动采购（基准）", summary.at[base.name, "逐年新增"], summary.at[base.name, "期末台数"],
        float(baseline.loc[2027, "设备净支出"]), float(baseline.loc[2027, "年度支出"]),
        "满足全部预算约束", baseline["覆盖单/日"].sum() * 365,
        summary.at[base.name, "三年支出"], summary.at[base.name, "寿命成本现值"],
    ],
    [
        "2027一次购齐全达标（无预算上限）", im_summary["逐年新增"], im_summary["期末台数"],
        im_y1_net, im_y1_spend,
        f"首年超净采购上限 {im_y1_net-3400:,.1f} 万、超总额 {im_y1_spend-4000:,.1f} 万（不可行）",
        im_annual["覆盖单/日"].sum() * 365, im_summary["三年支出"], im_summary["寿命成本现值"],
    ],
], columns=["策略", "逐年新增", "期末台数", "2027设备净支出", "2027年度支出", "预算可行性", "三年累计服务量", "三年财政支出", "寿命成本现值"]).set_index("策略")

plan_l5, _ = optimize(base, eval_life=5)
_, res_l5_reopt, _, _ = ledger(base, plan_l5, eval_life=5)
life_compare = pd.DataFrame([
    ["基准滚动（6 年设计寿命）", summary.at[base.name, "逐年新增"], summary.at[base.name, "期末台数"], summary.at[base.name, "三年支出"], summary.at[base.name, "寿命成本现值"]],
    ["同方案按 5 年寿命重估现值", summary.at[base.name, "逐年新增"], summary.at[base.name, "期末台数"], summary.at[base.name, "三年支出"], summary.at[base.name, "五年寿命成本现值"]],
    ["按 5 年寿命重新优化排期", res_l5_reopt["逐年新增"], res_l5_reopt["期末台数"], res_l5_reopt["三年支出"], res_l5_reopt["五年寿命成本现值"]],
], columns=["方案", "逐年新增", "期末台数", "三年财政支出", "对应寿命期成本现值"]).set_index("方案")

fixed_checks = []
for case in cases:
    _, res, _, _ = ledger(case, plans[base.name], check_budgets=False)
    fixed_checks.append([case.name, res["期末覆盖率%"], summary.at[case.name, "期末覆盖率%"], res["期末缺口"], summary.at[case.name, "期末缺口"]])
fixed = pd.DataFrame(fixed_checks, columns=["情景", "照原清单覆盖率%", "重算覆盖率%", "照原清单缺口", "重算缺口"]).set_index("情景")

# 绘图：导出 2 张 300 dpi 独立 PNG 至 论文/图片/
fonts = {f.name for f in font_manager.fontManager.ttflist}
for family in ["Hiragino Sans GB", "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]:
    if family in fonts:
        plt.rcParams["font.family"] = family
        break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False, "font.size": 11})

FIG_DIR = out.parent / "论文" / "图片"


def save_fig(fig, filename):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / filename, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 图 1：各预知情景下三年支出相对基准的变化
scenario_names = [c.name for c in cases[1:9]]
fig, ax = plt.subplots(figsize=(8.8, 4.0), layout="constrained")
impact = summary.loc[scenario_names, "较基准支出变化"].sort_values()
bars = ax.barh([k.replace("−", "-") for k in impact.index], impact, color=["#367c75" if v < 0 else "#ab6234" for v in impact])
ax.axvline(0, color="#6d7779", linewidth=0.8)
for bar, v in zip(bars, impact):
    ax.text(v + (18 if v >= 0 else -18), bar.get_y() + bar.get_height() / 2, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=9)
ax.set_xlim(impact.min() - 180, impact.max() + 210)
ax.set_xlabel("三年财政支出相对基准的变化（万元）")
ax.spines["left"].set_visible(False)
save_fig(fig, "图4_2_多因素三年支出灵敏度龙卷风图.png")

# 图 2：基准滚动方案 2027–2029 年度支出构成与覆盖率爬坡
fig, ax1 = plt.subplots(figsize=(8.4, 4.4), layout="constrained")
yrs_str = [str(y) for y in years]
comps = [("设备净支出", "#176985"), ("新增配套", "#428267"), ("运维", "#d08c3a"), ("电费", "#7a68a6")]
bottom = np.zeros(3)
for col, col_c in comps:
    vals_c = baseline[col].to_numpy()
    ax1.bar(yrs_str, vals_c, bottom=bottom, width=0.44, color=col_c, label=col)
    bottom += vals_c
for xi, tot in enumerate(bottom):
    ax1.text(xi, tot + 75, f"{tot:,.1f} 万", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#203a40")
ax1.set(xlabel="采购年度", ylabel="年度财政支出（万元）", ylim=(0, 4550))
ax1.axhline(4000, color="#8a3c20", linestyle=":", linewidth=1.1, label="年度额度 4,000 万")
ax2 = ax1.twinx()
ax2.spines["top"].set_visible(False)
cov_line = baseline["覆盖率%"].to_numpy()
ax2.plot(yrs_str, cov_line, color="#b65f34", marker="o", linewidth=2.2, label="全市覆盖率 (%)")
for xi, (cv, dy) in enumerate(zip(cov_line, [-14, 10, 10])):
    ax2.annotate(
        f"{cv:.1f}%", (xi, cv), xytext=(0, dy), textcoords="offset points",
        ha="center", va="center", color="#9c3d12", fontsize=9, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#b65f34", lw=0.7, alpha=0.92),
    )
ax2.set(ylabel="全市任务覆盖率（%）", ylim=(0, 116))
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=8.5)
save_fig(fig, "图4_1_基准滚动年度支出与覆盖率爬坡.png")

print(baseline.to_string(), summary.to_string(), procurement_compare.to_string(), life_compare.to_string(), fixed.loc[["2029任务−20%", base.name, "2029任务+20%"]].to_string(), sep="\n\n")
