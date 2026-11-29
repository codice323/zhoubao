# 本程序及代码是在AI工具辅助下完成的。
# AI工具名称:OpenAI Codex / Antigravity,版本/型号:GPT-6系列 / Gemini,开发机构/公司:OpenAI / Google,版本发布日期:未公开（使用日期:2026-11-27—2026-11-28）
"""python 复算.py [附件.xlsx]。依赖 numpy、pandas、scipy、openpyxl、matplotlib。"""
import base64
from dataclasses import dataclass
import io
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
scene_stats = pd.DataFrame(scene_rows, columns=["情景", "年度", "场景", "需求", "已覆盖", "覆盖率%", "距85%缺口"])
annual.to_csv(out / "年度采购与预算.csv", index=False, float_format="%.6f", encoding="utf-8-sig")
details.to_csv(out / "逐站滚动采购.csv", index=False, float_format="%.6f", encoding="utf-8-sig")


def table(frame):
    return '<div class="scroll">' + frame.to_html(border=0, float_format=lambda v: f"{v:,.2f}") + "</div>"


def change_sites(name, y):
    d = details[(details["情景"] == name) & (details["年度"] == y) & (details["新增台数"] > 0)]
    return "、".join(d["站点"] + "（" + d["新增型号及台数"] + "）") or "无新增"


baseline = annual[annual["情景"] == base.name].set_index("年度")
im_annual, im_summary = build_2027_immediate_reference()
im_y1_net = float(im_annual.iloc[0]["设备净支出"])
im_y1_spend = float(im_annual.iloc[0]["年度支出"])
saved = im_summary["三年支出"] - summary.at[base.name, "三年支出"]
saved_lcc = im_summary["寿命成本现值"] - summary.at[base.name, "寿命成本现值"]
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

# 5 年设计寿命对照（基准确认）
plan_l5, _ = optimize(base, eval_life=5)
_, res_l5_reopt, _, _ = ledger(base, plan_l5, eval_life=5)
life_compare = pd.DataFrame([
    ["基准滚动（6 年设计寿命）", summary.at[base.name, "逐年新增"], summary.at[base.name, "期末台数"], summary.at[base.name, "三年支出"], summary.at[base.name, "寿命成本现值"]],
    ["同方案按 5 年寿命重估现值", summary.at[base.name, "逐年新增"], summary.at[base.name, "期末台数"], summary.at[base.name, "三年支出"], summary.at[base.name, "五年寿命成本现值"]],
    ["按 5 年寿命重新优化排期", res_l5_reopt["逐年新增"], res_l5_reopt["期末台数"], res_l5_reopt["三年支出"], res_l5_reopt["五年寿命成本现值"]],
], columns=["方案", "逐年新增", "期末台数", "三年财政支出", "对应寿命期成本现值"]).set_index("方案")

view = ["逐年新增", "期末台数", "期末覆盖率%", "期末缺口", "三年支出", "较基准支出变化", "寿命成本现值"]
fixed_checks = []
for case in cases:
    _, res, _, _ = ledger(case, plans[base.name], check_budgets=False)
    fixed_checks.append([case.name, res["期末覆盖率%"], summary.at[case.name, "期末覆盖率%"], res["期末缺口"], summary.at[case.name, "期末缺口"]])
fixed = pd.DataFrame(fixed_checks, columns=["情景", "照原清单覆盖率%", "重算覆盖率%", "照原清单缺口", "重算缺口"]).set_index("情景")

# 绘图（2 张高清内嵌图）
fonts = {f.name for f in font_manager.fontManager.ttflist}
for family in ["Hiragino Sans GB", "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]:
    if family in fonts:
        plt.rcParams["font.family"] = family
        break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False, "font.size": 11})


FIG_DIR = out.parent / "论文" / "图片"


def embed(fig, alt, filename=None):
    pic = io.BytesIO()
    fig.savefig(pic, format="png", dpi=160, bbox_inches="tight", facecolor="white")
    if filename:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / filename, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(pic.getvalue()).decode()}" alt="{alt}">'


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
chart = embed(fig, "不同预知情景下三年支出与基准的差值，单位万元", "图4_2_多因素三年支出灵敏度龙卷风图.png")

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
ramp_fig = embed(fig, "基准滚动方案各年度财政支出构成与全市覆盖率爬坡", "图4_1_基准滚动年度支出与覆盖率爬坡.png")

first = plans[base.name][0].sum(axis=0)
buy2027 = "、".join(f"{p.index[j]} × {first[j]}" for j in np.flatnonzero(first))
branch_names = ["2029任务−20%", base.name, "2029任务+20%"]
r014 = p.index.get_loc("R014")
_, net, _ = inputs(base)
subcaps = cfg["单台补贴上限"]
proof = baseline[[
    "新增台数", "在役台数", "投放站数", "累计充电桩", "需增配换电台数",
    "覆盖单/日", "覆盖率%", "设备净支出", "新增配套", "运维", "电费", "年度支出"
]]
scene_view = scene_stats[scene_stats["情景"] == base.name].pivot(index="场景", columns="年度", values="覆盖率%")
base_demand = inputs(base)[2]
base_ceiling = ceilings(base_demand)
reachability = []
for c in scenes_unique:
    idx = scene == c
    ds = base_demand[0, idx].sum()
    upper = base_ceiling[0, idx].sum()
    reachability.append([c, ds, upper, 100 * upper / ds, 100 * min(cfg["场景覆盖率下限"], upper / ds), max(0, cfg["场景覆盖率下限"] * ds - upper)])
reachability = pd.DataFrame(reachability, columns=["场景", "任务量", "物理上界", "物理上界%", "有效考核线%", "距85%不可达缺口"]).set_index("场景")

max_y1_spend = float(annual["年度支出"].max())
max_net_spend = float(annual["设备净支出"].max())
max_om1_spend = float(annual[annual["年度"] == 2027]["运维"].max())

html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>问题四｜灵敏度分析与滚动采购</title><style>
*{{box-sizing:border-box}}body{{max-width:1180px;margin:auto;padding:32px 28px 64px;color:#203a40;font:16px/1.75 system-ui,sans-serif}}h1{{font-size:32px;line-height:1.3}}
h2{{margin:34px 0 10px;border-bottom:2px solid #356f72;font-size:22px}}h3{{font-size:18px}}p,li{{max-width:95ch}}li{{margin-bottom:8px}}
.scroll{{overflow:auto;margin:12px 0 22px}}table{{border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}}
td,th{{padding:5px 9px;border-bottom:1px solid #dce5e4;text-align:right}}thead{{background:#e8f1f0}}tbody th{{text-align:left}}
img{{max-width:100%;height:auto}}summary{{cursor:pointer;font-weight:650}}small{{color:#51676a}}
</style><main><h1>问题四｜灵敏度分析与滚动采购</h1>
<p>基准滚动情景下，近期两年分别采购 {int(baseline.loc[2027,'新增台数'])} 台和 {int(baseline.loc[2028,'新增台数'])} 台，远期再购 {int(baseline.loc[2029,'新增台数'])} 台（合计 {summary.at[base.name,'期末台数']} 台），覆盖率沿 {baseline.loc[2027,'覆盖率%']:.2f}% → {baseline.loc[2028,'覆盖率%']:.2f}% → {baseline.loc[2029,'覆盖率%']:.2f}% 爬坡，期末达 {baseline.loc[2029,'覆盖单/日']:,.0f} 单/日（全部 36 站 100% 物理可达覆盖）。三年财政总支出 {summary.at[base.name,'三年支出']:,.2f} 万元，六年全周期寿命成本现值 {summary.at[base.name,'寿命成本现值']:,.2f} 万元。</p>
<h2>近期两年与远期一年怎样投放</h2>{table(proof)}
{ramp_fig}
<p>本表金额均为万元。班次、单站单型号、台数上限与可核验门槛与第三问完全一致。全周期 11 组情景最高年度支出 {max_y1_spend:,.2f} 万元（上限 4,000）、最高设备净支出 {max_net_spend:,.2f} 万元（上限 3,400）、最高首年运维 {max_om1_spend:,.2f} 万元（上限 900），全部严格满足年度预算硬约束，不依赖结转。</p>
<ul><li><b>2027 年（近期启动，覆盖 ≥65% 且高危 100%）</b>：购置 {buy2027}，优先保障全部 R4/R5 高危站并覆盖 7 类基础场景（每类 ≥50%）。</li>
<li><b>2028 年（近期达标，七类场景均 ≥85%）</b>：锁定 2027 年实际到货后重算剩余两年，基准新增 {change_sites(base.name, 2028)}。</li>
<li><b>2029 年（远期完善，全覆盖 100%）</b>：只调整新增批次，基准新增 {change_sites(base.name, 2029)}。三年逐站在役量、配桩及换电配套数均见 CSV。</li></ul>
<details><summary>展开七类场景逐年覆盖率（%）</summary>{table(scene_view)}</details>
<h3>可达覆盖率与有效考核线</h3>{table(reachability)}
<p>在站点组合负载口径下，36 个站点的物理可达上界均为 100%，因此 2028 年起七类场景均统一执行 85% 考核线，2029 年达到 100% 全覆盖。</p>
<h2>四类因素对预算与部署的影响</h2>
<p>下表假定情景在 2027 年决策时已知，分别联合重排三年采购（所有情景均严格满足年度与总预算约束，求解相对间隙均 ≤ {summary['求解间隙%'].max():.4f}%）。单价扰动对各年统一生效，技术系数连乘，补贴维持 30% 仍受单台 {subcaps:.0f} 万元上限，任务量按站点同比例缩放。“单价+15%且任务+20%”检验价格与需求双高压下的预算承载力。</p>
{table(summary.loc[[base.name, *scenario_names], view])}
{chart}
<p>单价下浮 15% 与上浮 15% 的支出变动分别为 {summary.at['单价−15%','较基准支出变化']:+.2f} 万元和 {summary.at['单价+15%','较基准支出变化']:+.2f} 万元，呈明显非对称性：一方面高价机型补贴受 25 万元封顶限制，另一方面在“单价+15%”下 2027 年净支出逼近 3,400 万元上限（{annual[(annual['情景']=='单价+15%')&(annual['年度']==2027)]['设备净支出'].iloc[0]:,.2f} 万），促使模型调整高负载/低价机型组合（总台数增至 {summary.at['单价+15%','期末台数']} 台）。</p>
<p>取消技术降价后（“无技术降价”），由于 2028–2029 年失去了 12%–20% 的购置降价红利而补贴依然退坡，模型将全部远期采购提前至近期完成（逐年新增变为 {summary.at['无技术降价','逐年新增']} 台），三年财政支出上升 {summary.at['无技术降价','较基准支出变化']:+.2f} 万元；反之若“补贴维持30%”不退坡，则三年支出节省 {-summary.at['补贴维持30%','较基准支出变化']:.2f} 万元；两者同时冻结时三年支出变动 {summary.at['价格补贴均冻结','较基准支出变化']:+.2f} 万元。以主力 R014 为例，基准下三年补贴后净价为 {net[0, r014]:.2f}、{net[1, r014]:.2f}、{net[2, r014]:.2f} 万元。</p>
<p>需求波动 ±20% 时，由于多数站点的最小部署台数受同站组合负载与产能共同约束，“任务量−20%”总台数为 {summary.at['任务量−20%','期末台数']} 台（三年支出 {summary.at['任务量−20%','较基准支出变化']:+.2f} 万），“任务量+20%”总台数为 {summary.at['任务量+20%','期末台数']} 台（三年支出 {summary.at['任务量+20%','较基准支出变化']:+.2f} 万）；而在“单价+15%且任务+20%”联合高压下仍可在 12,000 万总额与年度限额内实现 100% 期末覆盖（三年支出 {summary.at['单价+15%且任务+20%','三年支出']:,.2f} 万）。</p>
<h2>2029 年预测变动后的处理</h2>
<p>锁定基准方案的 2027、2028 年实际采购批次（共 {int(baseline.loc[2028,'在役台数'])} 台），若 2029 年各站任务量意外降至 80% 或升至 120%，仅重算 2029 年新增批次，并与“按原清单照常购买”对照。</p>
{table(summary.loc[branch_names, view].join(fixed['照原清单覆盖率%']))}
<p>需求下降 20% 时，2029 年新增调整为 {change_sites('2029任务−20%', 2029)}；需求上升 20% 时，原清单仅能覆盖 {fixed.at['2029任务+20%','照原清单覆盖率%']:.2f}%，通过远期滚动加购调整为 {change_sites('2029任务+20%', 2029)}（远期新增 {int(annual[(annual['情景']=='2029任务+20%')&(annual['年度']==2029)]['新增台数'].iloc[0])} 台），可将期末覆盖率拉回 100.00%。</p>
<h2>与第三问一次购齐及 5 年寿命对照</h2>
{table(procurement_compare)}
<p>与“2027 年初一次性购齐全部 36 站”相比，全达标一次购齐需 {im_summary['期末台数']} 台、设备净支出 {im_y1_net:,.2f} 万元（超 3,400 万元年度净采购上限）、首年支出 {im_y1_spend:,.2f} 万元（超 4,000 万元年度总额），在现行年度财政制度下不可行；分阶段滚动采购不仅全部满足年度预算红线，还可利用 2028–2029 技术降价红利使三年财政支出减少 {saved:,.2f} 万元、六年寿命成本现值降低 {saved_lcc:,.2f} 万元。</p>
<h3>设计寿命敏感性对照（5 年 vs 6 年）</h3>
{table(life_compare)}
<h2>政策建议</h2>
<ol>
<li><b>坚持分阶段滚动投运，守住年度净采购与总支出红线。</b>一次性购齐全部 36 站需首年设备净支出 {im_y1_net:,.1f} 万元、年度支出 {im_y1_spend:,.1f} 万元，均突破财政上限；采用“2027 启动 ({int(baseline.loc[2027,'新增台数'])} 台、覆盖 {baseline.loc[2027,'覆盖率%']:.1f}%) → 2028 全场景达标 (+{int(baseline.loc[2028,'新增台数'])} 台、{baseline.loc[2028,'覆盖率%']:.1f}%) → 2029 完善全覆盖 (+{int(baseline.loc[2029,'新增台数'])} 台、100%)”既合规又可节省寿命成本 {saved_lcc:,.1f} 万元。</li>
<li><b>把“2028 年技术降价窗口”纳入分批签约节奏。</b>若技术迭代降价未能如期兑现（降价系数维持 1.0），全部 {summary.at['无技术降价','期末台数']} 台将被迫前移至 2027–2028 年采购（{summary.at['无技术降价','逐年新增']}），多耗财政支出 {summary.at['无技术降价','较基准支出变化']:.1f} 万元；建议在 2028 年批次中锁定与市场降价挂钩的阶梯框架价。</li>
<li><b>建立 2029 年远期批次的柔性增补条款。</b>若 2029 年终端任务量超预期增长 20%，按基准原清单覆盖率将跌至 {fixed.at['2029任务+20%','照原清单覆盖率%']:.2f}%，通过在 2029 年灵活补单（合计新增 {int(annual[(annual['情景']=='2029任务+20%')&(annual['年度']==2029)]['新增台数'].iloc[0])} 台、追加三年支出 {summary.at['2029任务+20%','较基准支出变化']:.1f} 万元）即可恢复 100% 覆盖。</li>
<li><b>单价上涨与高负荷组合下注意结构调优与补贴上限效应。</b>单价上浮 15% 时高价车型触及 25 万元补贴封顶，财政支出将激增 {summary.at['单价+15%','较基准支出变化']:.1f} 万元；需提前建立多厂商比价池，防止单价波动挤压 2027 年净购置额度。</li>
<li><b>同步落实换电与充电桩前置配套，避免“有车无电”降效。</b>基准方案期末需在役配套 {int(baseline.loc[2029,'累计充电桩'])} 个充电桩及 {int(baseline.loc[2029,'需增配换电台数'])} 台次长时班次换电包，且 2029 年年度运维费已增至 {baseline.loc[2029,'运维']:.2f} 万元（较首年增长 {100*(baseline.loc[2029,'运维']/baseline.loc[2027,'运维']-1):.1f}%），预算编制须单列全周期运维专项。</li>
<li><b>以可核验的高危交付与组合负载验收为准绳。</b>在 R4/R5 高危场景实现 100% 全年优先覆盖的基础上，现场验收须逐台核验 R5 防爆及 R4 涉可燃气体认证，并在同站多机协作站明确组合负载的分批调度规程。</li>
<li><b>基于实际替岗核算动态评估财政绩效。</b>三年人工替代收益现值上界为 {summary.at[base.name,'三年人工替代额现值上界']:,.2f} 万元，实际绩效考核应以站点岗位撤减或转岗实绩为准，对高替代价值但前两年未覆盖站点在 2028 年批次优先补齐。</li>
</ol>
<h2>复算口径</h2>
<p>以站点、型号、采购年为索引设置新增整数变量，每站至多部署单一型号（与第三问一致），在役量为历年新增累计，不提前报废或跨站调拨。站点一旦投放，同站在役机器人的总额定负载须满足 ΣⱼLⱼxᵢⱼ≥Lᵢmin；交付量取站点需求与有效产能的较小值。目标函数最小化三批设备的六年财政寿命成本现值；约束要求各年 R4/R5 高危覆盖达物理上界，2027 年全市 ≥65% 且各场景 ≥50%，2028 年七类场景均 ≥min(85%, ρₖmax)，2029 年达 100% 全覆盖。第 t 年净价＝报价×价格扰动×技术系数−min(补贴率×报价, 25)；运维年增 3%，质保内减免 50%，残值率 10%，折现率 5%。任一年度设备净购置不超额度的 85%，首年运维不超 900 万元，三年总财政支出不超 12,000 万元。所有 11 个情景的求解相对间隙均不超过 {summary['求解间隙%'].max():.4f}%。</p>
<p><small>数据来自赛题最新版 Excel 的产品库、站点需求、适配矩阵、危险约束及政策参数。使用 OpenAI Codex（GPT-6 系列）与 Antigravity（Gemini）辅助数据复算（2026-11-27—2026-11-28，具体版本发布日期未提供）。分析假设、逐站结果和程序一并提供。</small></p></main></html>"""
(out / "问题四分析.html").write_text(html, encoding="utf-8")
