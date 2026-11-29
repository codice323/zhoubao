# 本程序及代码是在AI工具辅助下完成的。
# AI工具名称:OpenAI Codex / Antigravity,版本/型号:GPT-6系列 / Gemini,开发机构/公司:OpenAI / Google,版本发布日期:未公开（使用日期:2026-11-27—2026-11-29）
"""依据官方竞赛模板与四问已复算结果生成 Word 论文。
用法：/opt/anaconda3/bin/python3 论文/生成论文初稿.py
"""

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import re
import sys
import zipfile

from lxml import etree
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from attachment_schema import (
    apply_product_corrections,
    default_book,
    read_sites,
    service_hours,
    shift_multiplier,
    site_technical_eligibility,
    validate_workbook,
)

TEMPLATE_DOCX = next(ROOT.glob("*数学周报竞赛论文模板*.docx"))
FIG_DIR = ROOT / "论文" / "图片"
OUT_DOCX = ROOT / "论文" / "具身智能机器人示范应用产品的评价与优化_论文正式版.docx"
PAPER_TITLE = "具身智能机器人示范应用产品的综合评价与分阶段采购优化模型"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
CP_NS = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
DC_NS = "http://purl.org/dc/elements/1.1/"
DCT_NS = "http://purl.org/dc/terms/"


def w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def fmt_num(v, digits=2):
    if pd.isna(v):
        return "—"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    return f"{float(v):,.{digits}f}"


def compute_paper_data():
    """直接读取更正版附件与已生成的 CSV，并复现 Q1/Q2 统计及 Q3/Q4 对照，保证口径完全一致。"""
    book = default_book(ROOT)
    p = pd.read_excel(book, sheet_name="01-附件1产品库", header=1).set_index("产品编号").sort_index()
    p.columns = [
        "型号", "机型", "厂商", "自由度", "负载", "速度", "续航", "误差",
        "感知", "泛化", "IP", "防爆", "单价", "年运维", "质保", "TRL", "产能",
    ]
    p = apply_product_corrections(p)
    s = read_sites(book)
    matrix = pd.read_excel(book, sheet_name="03-附件3适配矩阵", header=1).set_index("站点编号").loc[s.index, p.index]
    rules = pd.read_excel(book, sheet_name="04-附件3b危险约束", header=1, index_col=0)
    cfg = pd.read_excel(book, sheet_name="05-附件4政策参数", header=1).set_index("参数名称")["取值"]
    validate_workbook(p, s, matrix, rules, cfg)
    elig_df = site_technical_eligibility(p, s, matrix, rules, ip_col="IP", err_col="误差", include_r4_chem=True)

    # ---------------- 问题一同源复算 ----------------
    units = {
        "自由度": "DOF", "负载": "kg", "速度": "m/s", "续航": "h", "误差": "mm",
        "泛化": "分", "产能": "单/日", "单价": "万元", "年运维": "万元/年", "质保": "年", "TRL": "级",
    }
    rename_desc = {"误差": "重复定位误差", "泛化": "智能泛化评分", "产能": "标称日产能"}
    desc = p[list(units)].describe().T.rename(
        columns={"mean": "均值", "std": "标准差", "min": "最小", "25%": "Q1", "50%": "中位数", "75%": "Q3", "max": "最大"}
    ).drop(columns="count")
    desc.insert(0, "单位", pd.Series(units))
    desc.index = [rename_desc.get(idx, idx) for idx in desc.index]

    perf_cols = ["自由度", "负载", "速度", "续航", "误差", "泛化", "产能"]
    v = p[perf_cols].copy()
    v["误差"] *= -1
    p["性能分"] = ((v - v.min()) / (v.max() - v.min())).mean(axis=1) * 100
    ip = p["IP"].str.extract(r"IP(\d)(\d)").astype(float)
    ip.columns = ["防尘", "防水"]
    cluster_raw = pd.concat([v, p[["单价", "年运维"]], ip, p["防爆"].eq("是").astype(int).rename("防爆"), p[["质保", "TRL"]]], axis=1)
    feature_groups = [perf_cols, ["单价", "年运维"], ["防尘", "防水"], ["防爆"], ["质保", "TRL"]]
    x = np.column_stack([StandardScaler().fit_transform(cluster_raw[cols]) / np.sqrt(len(cols)) for cols in feature_groups])
    base_model = KMeans(n_clusters=3, n_init=100, random_state=2026).fit(x)
    groups = base_model.labels_
    prof_tmp = pd.DataFrame({"性能分": p["性能分"], "防爆": p["防爆"].eq("是").astype(int)}, index=p.index).groupby(groups).mean()
    special_g = prof_tmp["防爆"].idxmax()
    flagship_g = prof_tmp.drop(special_g)["性能分"].idxmax()
    order = ["旗舰型", "性价比主力", "特种专用"]
    p["产品群"] = [order[2] if g == special_g else order[0] if g == flagship_g else order[1] for g in groups]

    val_rows = []
    for k in range(2, 7):
        lb = KMeans(n_clusters=k, n_init=100, random_state=2026).fit_predict(x)
        val_rows.append([k, silhouette_score(x, lb), calinski_harabasz_score(x, lb), davies_bouldin_score(x, lb)])
    q1_val = pd.DataFrame(val_rows, columns=["聚类数K", "轮廓系数", "CH指数", "DB指数"]).set_index("聚类数K")

    rng1 = np.random.default_rng(20261127)
    ari_scores = []
    for _ in range(200):
        samp = np.sort(rng1.choice(len(p), size=round(0.8 * len(p)), replace=False))
        slb = KMeans(n_clusters=3, n_init=20, random_state=int(rng1.integers(0, 2**31 - 1))).fit_predict(x[samp])
        ari_scores.append(adjusted_rand_score(groups[samp], slb))
    ari_arr = np.asarray(ari_scores)

    q1_profile = p.groupby("产品群").agg(
        款数=("型号", "size"), 均价=("单价", "mean"), 均性能分=("性能分", "mean"),
        均负载=("负载", "mean"), 均续航=("续航", "mean"), 均泛化=("泛化", "mean"),
        均产能=("产能", "mean"), 防爆款数=("防爆", lambda a: a.eq("是").sum()),
    ).loc[order]
    q1_profile["标称产能/均价"] = q1_profile["均产能"] / q1_profile["均价"]

    factor = float(cfg["单台日均产能折算系数"])
    base_sets, matrix_sets, strict_sets, site_rows = {}, {}, {}, []
    for sid, r in s.iterrows():
        limits = (
            p["机型"].isin(r["接受机型"].split(";"))
            & (p["自由度"] >= r["最低自由度"])
            & (p["续航"] >= r["最低续航"])
            & (p["误差"] <= r["最大误差"])
            & (p["泛化"] >= r["最低泛化"])
        )
        base_sets[sid] = set(p.index[limits])
        matrix_sets[sid] = set(matrix.columns[matrix.loc[sid] >= 0])
        strict = p.index[elig_df.loc[sid]]
        if not (len(strict) and r["台数上限"] * p.loc[strict, "负载"].max() >= r["最低负载"]):
            strict = strict[:0]
        strict_sets[sid] = set(strict)
        cap = r["台数上限"] * factor * p.loc[strict, "产能"].max() if len(strict) else 0.0
        site_rows.append([sid, r["场景"], r["名称"], r["风险"], r["任务量"], r["人力"], r["人工成本"], len(strict), max(0.0, r["任务量"] - cap)])
    sites_q1 = pd.DataFrame(site_rows, columns=["站点", "场景", "名称", "风险", "任务量", "人力", "人工成本", "复核款数", "缺口下界"]).set_index("站点")

    scene_rows = []
    for sc_name, g in sites_q1.groupby("场景", sort=False):
        union = lambda dmap: len(set().union(*(dmap[i] for i in g.index)))
        dsum = float(g["任务量"].sum())
        ub, um, us = union(base_sets), union(matrix_sets), union(strict_sets)
        scene_rows.append([
            sc_name, len(g), dsum, 100 * dsum / sites_q1["任务量"].sum(),
            int(g["人力"].sum()), float(g["人工成本"].sum()),
            int(g["风险"].isin(["R4", "R5"]).sum()),
            ub, um, us, int(g["复核款数"].min()), dsum / ub, dsum / um, float(g["缺口下界"].sum()),
        ])
    q1_scene = pd.DataFrame(
        scene_rows,
        columns=["场景", "站数", "任务量", "占比%", "人力", "人工成本", "R4/R5站数", "初筛并集", "矩阵并集", "复核并集", "单站最少", "初筛强度", "矩阵强度", "缺口下界"],
    ).set_index("场景")

    single_ok = pd.Series({sid: (elig_df.loc[sid] & (p["负载"] >= r["最低负载"])).any() for sid, r in s.iterrows()})
    q1_load_cmp = pd.DataFrame([
        ["单机严格负载（单台即达标）", int(single_ok.sum()), int((~single_ok).sum()), float(s.loc[single_ok, "任务量"].sum()), 100 * float(s.loc[single_ok, "任务量"].sum()) / float(s["任务量"].sum())],
        ["站点组合负载（同站协同并行）", int(sites_q1["复核款数"].gt(0).sum()), int(sites_q1["复核款数"].eq(0).sum()), float(s["任务量"].sum()), 100.0],
    ], columns=["负载口径", "可行站数", "无可行站数", "可行任务量", "可行覆盖上限%"])

    # ---------------- 问题二读 CSV + 权重与扰动复核 ----------------
    q2_all = pd.read_csv(ROOT / "问题二" / "48款评分与站点.csv").set_index("产品编号")

    def scaling(ser, cost=False):
        span = ser.max() - ser.min()
        return 100 * ((ser.max() - ser) if cost else (ser - ser.min())) / span

    def critic_w(frame):
        std = frame.std(ddof=0).to_numpy()
        corr = frame.corr().to_numpy()
        info = std * (1 - corr).sum(axis=1)
        return info / info.sum()

    hw = pd.DataFrame(index=rules.index, columns=p.index, dtype=bool)
    for rk, rr in rules.iterrows():
        need = rr["最低防护等级"]
        ip_pass = (p["IP"].str[2].astype(int) >= int(need[2])) & (p["IP"].str[3].astype(int) >= int(need[3]))
        hw.loc[rk] = ip_pass & (p["防爆"].eq("是") if rr["是否强制防爆认证"].startswith("是") else True)
    axes = pd.DataFrame({
        "性能": pd.concat([scaling(p[c], cost=(c == "误差")) for c in ["自由度", "负载", "速度", "续航", "误差", "泛化"]], axis=1).mean(axis=1),
        "经济": 0.4 * scaling(p["单价"], True) + 0.4 * scaling(p["年运维"], True) + 0.2 * scaling(p["质保"]),
        "适配": elig_df.groupby(s["场景"]).mean().mean(axis=0) * 100,
        "安全": hw.mean() * 100,
        "成熟度": scaling(p["TRL"]),
    }, index=p.index)
    w_policy = np.array([0.30, 0.20, 0.25, 0.15, 0.10])
    w_raw_critic = critic_w(axes)
    w_critic = critic_w(axes.apply(scaling))
    w_comb = 0.5 * w_policy + 0.5 * w_critic
    w_comb /= w_comb.sum()

    q2_weights = pd.DataFrame({
        "权重方案": ["政策偏好权重", "原尺度 CRITIC（对照）", "重归一化 CRITIC 权重", "等比例组合权重（主模型）"],
        "性能(%)": [w_policy[0] * 100, w_raw_critic[0] * 100, w_critic[0] * 100, w_comb[0] * 100],
        "经济(%)": [w_policy[1] * 100, w_raw_critic[1] * 100, w_critic[1] * 100, w_comb[1] * 100],
        "适配(%)": [w_policy[2] * 100, w_raw_critic[2] * 100, w_critic[2] * 100, w_comb[2] * 100],
        "安全(%)": [w_policy[3] * 100, w_raw_critic[3] * 100, w_critic[3] * 100, w_comb[3] * 100],
        "成熟度(%)": [w_policy[4] * 100, w_raw_critic[4] * 100, w_critic[4] * 100, w_comb[4] * 100],
    })

    # ---------------- 问题三读 CSV + 2027 全覆盖诊断 & 5/6 年寿命核算 ----------------
    q3_stations = pd.read_csv(ROOT / "问题三" / "三套方案逐站采购.csv")
    q3_swaps = pd.read_csv(ROOT / "问题三" / "推荐方案换电清单.csv")

    gross27 = p["单价"] * cfg["技术降价系数（2027）"]
    net27 = gross27 - np.minimum(gross27 * cfg["2027 年购置补贴比例"], cfg["单台补贴上限"])
    life = int(cfg["设备设计寿命"])
    rate = float(cfg["折现率"])
    disc6 = (1 + rate) ** (-np.arange(1, life + 1, dtype=float))
    disc5 = (1 + rate) ** (-np.arange(1, 6, dtype=float))
    op_mat = np.array([p["年运维"] * cfg["运维成本年增系数"] ** a * (1 - cfg["质保期内运维减免"] * (p["质保"] > a)) for a in range(life)])
    base_lcc6 = net27 + disc6 @ op_mat - gross27 * cfg["残值率"] * disc6[-1]
    base_lcc5 = net27 + disc5 @ op_mat[:5] - gross27 * cfg["残值率"] * disc5[-1]

    # 从 q3_stations 重建三套方案汇总、分场景、厂商与 5/6 年寿命对照
    q3_sum_rows, q3_scene_rows, q3_life_rows = [], [], []
    plan_order = ["成本效率型", "推荐折中型", "覆盖优先型"]
    total_demand = float(s["任务量"].sum())
    risk_demand = float(s.loc[s["风险"].isin(["R4", "R5"]), "任务量"].sum())
    for pname in plan_order:
        sub = q3_stations[q3_stations["方案"] == pname].set_index("站点编号").loc[s.index]
        sc_cov = sub.groupby("场景")["覆盖"].sum()
        sc_dem = sub.groupby("场景")["需求"].sum()
        sc_rates = (sc_cov / sc_dem).to_numpy()
        ordered_rates = np.sort(sc_rates)
        n_r = len(ordered_rates)
        gini = float((np.arange(1, n_r + 1) * 2 - n_r - 1) @ ordered_rates / (n_r * ordered_rates.sum()))
        gross_sum, lcc5_sum, op2_sum, op3_sum = 0.0, 0.0, 0.0, 0.0
        for sid, row in sub.iterrows():
            txt = str(row["产品及数量"])
            if txt != "—":
                pid, cnt_s = txt.split("×")
                cnt = int(cnt_s)
                j_idx = p.index.get_loc(pid)
                ch = int(row["桩数"])
                pw = float(row["年电费"])
                gross_sum += cnt * float(gross27[pid])
                lcc5_sum += (
                    cnt * float(base_lcc5[pid])
                    + cfg["单站配套改造费"] + ch * cfg["充电桩单价"]
                    + float(disc5.sum()) * pw
                )
                op2_sum += cnt * float(op_mat[1, j_idx])
                op3_sum += cnt * float(op_mat[2, j_idx])
        y2_spend = op2_sum + float(sub["年电费"].sum())
        y3_spend = op3_sum + float(sub["年电费"].sum())
        y3_total = float(sub["首年支出"].sum()) + y2_spend + y3_spend
        lcc6_sum = float(sub["寿命成本"].sum())
        q3_sum_rows.append({
            "方案": pname,
            "求解方法": "NSGA-II（含可行修复）" if pname != "覆盖优先型" else "MILP 精确求解（0.00%）",
            "台数": int(sub["台数"].sum()),
            "投放站数": int(sub["台数"].gt(0).sum()),
            "充电桩": int(sub["桩数"].sum()),
            "任务覆盖": float(sub["覆盖"].sum()),
            "覆盖率%": 100 * float(sub["覆盖"].sum()) / total_demand,
            "场景标准差pp": float(sc_rates.std() * 100),
            "基尼系数": gini,
            "最低场景%": float(sc_rates.min() * 100),
            "替代人力": float(sub["可替代人力当量"].sum()),
            "高危覆盖%": 100 * float(sub.loc[s["风险"].isin(["R4", "R5"]), "覆盖"].sum()) / risk_demand,
            "设备原价": gross_sum,
            "设备净支出": float(sub["设备净支出"].sum()),
            "配套": float(sub["配套"].sum()),
            "首年运维": float(sub["首年运维"].sum()),
            "年电费": float(sub["年电费"].sum()),
            "首年支出": float(sub["首年支出"].sum()),
            "次年支出": y2_spend,
            "第三年支出": y3_spend,
            "三年支出": y3_total,
            "寿命成本": lcc6_sum,
            "五年寿命成本": lcc5_sum,
        })
        q3_life_rows.append({
            "方案": pname, "五年寿命成本": lcc5_sum, "六年寿命成本": lcc6_sum,
            "六年较五年增加": lcc6_sum - lcc5_sum, "增幅%": 100 * (lcc6_sum - lcc5_sum) / lcc5_sum,
        })
    q3_summary = pd.DataFrame(q3_sum_rows).set_index("方案")
    q3_life = pd.DataFrame(q3_life_rows).set_index("方案")

    # 七类场景覆盖表
    q3_scene_cov = q3_stations.pivot_table(index="场景", columns="方案", values="覆盖", aggfunc="sum")
    q3_scene_dem = q3_stations[q3_stations["方案"] == "推荐折中型"].groupby("场景")["需求"].sum()
    q3_scene_pct = q3_scene_cov.div(q3_scene_dem, axis=0) * 100
    q3_scene_pct = q3_scene_pct.loc[q1_scene.index, plan_order]
    q3_scene_pct.insert(0, "日均需求", q3_scene_dem.loc[q1_scene.index])

    # 推荐方案厂商集中度
    rec_sub = q3_stations[q3_stations["方案"] == "推荐折中型"]
    mix_counter = Counter()
    for txt in rec_sub["产品及数量"]:
        if str(txt) != "—":
            pid, cnt = str(txt).split("×")
            mix_counter[pid] += int(cnt)
    rec_mix_df = pd.DataFrame([
        [pid, p.at[pid, "型号"], p.at[pid, "机型"], p.at[pid, "厂商"], cnt, cnt * float(net27[pid])]
        for pid, cnt in sorted(mix_counter.items())
    ], columns=["产品编号", "型号", "机型", "厂商", "台数", "设备净支出"])
    q3_vendor = rec_mix_df.groupby("厂商").agg(
        产品编号=("产品编号", lambda x: "、".join(x)),
        台数=("台数", "sum"),
        设备净支出=("设备净支出", "sum"),
    ).sort_values("台数", ascending=False)
    q3_vendor["台数占比%"] = 100 * q3_vendor["台数"] / q3_vendor["台数"].sum()
    q3_vendor["净采购占比%"] = 100 * q3_vendor["设备净支出"] / q3_vendor["设备净支出"].sum()

    # ---------------- 问题四读 CSV + 2027 一次购齐对照 ----------------
    q4_annual = pd.read_csv(ROOT / "问题四" / "年度采购与预算.csv")
    q4_detail = pd.read_csv(ROOT / "问题四" / "逐站滚动采购.csv")
    q4_base = q4_annual[q4_annual["情景"] == "基准滚动"].set_index("年度")

    # 计算 11 个情景的 6年LCC / 5年LCC / 3年人工现值上界
    years_list = (2027, 2028, 2029)
    tech_arr = np.array([float(cfg[f"技术降价系数（{y}）"]) for y in years_list])
    sub_arr = np.array([float(cfg[f"{y} 年购置补贴比例"]) for y in years_list])
    wage_arr = np.array([1.0, float(cfg["人力成本上涨系数（2028）"]), float(cfg["人力成本上涨系数（2029）"])])
    shifts_s = s["时段"].map(shift_multiplier).to_numpy()
    energy_vec = shifts_s / 2 * float(cfg["单台日均能耗"]) * 365 * float(cfg["电价"]) / 10000
    scen_meta = {
        "基准滚动": (1.0, True, True, 1.0),
        "单价−15%": (0.85, True, True, 1.0),
        "单价+15%": (1.15, True, True, 1.0),
        "无技术降价": (1.0, False, True, 1.0),
        "补贴维持30%": (1.0, True, False, 1.0),
        "价格补贴均冻结": (1.0, False, False, 1.0),
        "任务量−20%": (1.0, True, True, 0.8),
        "任务量+20%": (1.0, True, True, 1.2),
        "单价+15%且任务+20%": (1.15, True, True, 1.2),
        "2029任务−20%": (1.0, True, True, 0.8),
        "2029任务+20%": (1.0, True, True, 1.2),
    }

    q4_scen_rows = []
    for sc_name, (pf, tk, tp, lf) in scen_meta.items():
        an_sc = q4_annual[q4_annual["情景"] == sc_name].set_index("年度")
        dt_sc = q4_detail[q4_detail["情景"] == sc_name]
        gross_sc = (tech_arr if tk else np.ones(3))[:, None] * p["单价"].to_numpy() * pf
        sub_sc = (sub_arr if tp else np.repeat(sub_arr[0], 3))[:, None]
        net_sc = gross_sc - np.minimum(gross_sc * sub_sc, float(cfg["单台补贴上限"]))

        # 由各年新增明细精确累加 6年 / 5年全寿命现值（与问题四/复算.py 口径完全一致）
        lcc6, lcc5 = 0.0, 0.0
        for t, yr in enumerate(years_list):
            df_yr = dt_sc[dt_sc["年度"] == yr].set_index("站点").loc[s.index]
            yr_disc6 = disc6 / (1 + rate) ** t
            yr_disc5 = disc5 / (1 + rate) ** t
            new_piles = int(an_sc.at[yr, "累计充电桩"]) - (int(an_sc.at[years_list[t - 1], "累计充电桩"]) if t > 0 else 0)
            new_sites = int(an_sc.at[yr, "投放站数"]) - (int(an_sc.at[years_list[t - 1], "投放站数"]) if t > 0 else 0)
            infra_t = float(cfg["单站配套改造费"]) * new_sites + float(cfg["充电桩单价"]) * new_piles
            op_coeff_6 = np.array([cfg["运维成本年增系数"] ** a * (1 - cfg["质保期内运维减免"] * (p["质保"].to_numpy() > a)) for a in range(life)])
            om_base = p["年运维"].to_numpy()

            dev_cost6, dev_cost5 = 0.0, 0.0
            for i_s, sid in enumerate(s.index):
                add_txt = str(df_yr.at[sid, "新增型号及台数"])
                if add_txt != "—":
                    pid, cnt_s = add_txt.split("×")
                    cnt = int(cnt_s)
                    j_p = p.index.get_loc(pid)
                    op_yr_j = om_base[j_p] * op_coeff_6[:, j_p]
                    dev_cost6 += cnt * (
                        net_sc[t, j_p] / (1 + rate) ** t
                        + yr_disc6 @ op_yr_j
                        - gross_sc[t, j_p] * float(cfg["残值率"]) * yr_disc6[-1]
                        + float(yr_disc6.sum()) * energy_vec[i_s]
                    )
                    dev_cost5 += cnt * (
                        net_sc[t, j_p] / (1 + rate) ** t
                        + yr_disc5 @ op_yr_j[:5]
                        - gross_sc[t, j_p] * float(cfg["残值率"]) * yr_disc5[-1]
                        + float(yr_disc5.sum()) * energy_vec[i_s]
                    )
            lcc6 += infra_t / (1 + rate) ** t + dev_cost6
            lcc5 += infra_t / (1 + rate) ** t + dev_cost5

        labor_pv = float(sum(float(an_sc.at[yr, "人工成本替代上界"]) / (1 + rate) ** (t + 1) for t, yr in enumerate(years_list)))
        spend3 = float(an_sc["年度支出"].sum())
        fixed_cov = np.nan
        if sc_name.startswith("2029任务"):
            df_base29 = q4_detail[(q4_detail["情景"] == "基准滚动") & (q4_detail["年度"] == 2029)].set_index("站点").loc[s.index]
            d29 = s["任务量"].to_numpy() * lf
            cap29 = np.zeros(len(s))
            for i_s, sid in enumerate(s.index):
                act_txt = str(df_base29.at[sid, "在役型号及台数"])
                if act_txt != "—":
                    pid, cnt_s = act_txt.split("×")
                    cap29[i_s] = int(cnt_s) * float(p.at[pid, "产能"]) * factor * shifts_s[i_s] / 2
            fixed_cov = 100 * float(np.minimum(d29, cap29).sum()) / float(d29.sum())
        q4_scen_rows.append({
            "情景": sc_name,
            "逐年新增": "/".join(str(int(an_sc.at[y, "新增台数"])) for y in years_list),
            "期末台数": int(an_sc.at[2029, "在役台数"]),
            "期末覆盖率%": float(an_sc.at[2029, "覆盖率%"]),
            "三年支出": spend3,
            "六年LCC": lcc6,
            "五年LCC": lcc5,
            "三年人工PV上界": labor_pv,
            "期末换电台数": int(an_sc.at[2029, "需增配换电台数"]),
            "照原清单覆盖率%": fixed_cov,
        })
    q4_summary = pd.DataFrame(q4_scen_rows).set_index("情景")
    q4_summary["较基准变化"] = q4_summary["三年支出"] - q4_summary.at["基准滚动", "三年支出"]

    # 精确求解 2027 一次购齐全覆盖最小 LCC（与问题三 diagnose 及问题四一次购齐对照口径完全一致）
    im_op1, im_op2, im_op3, im_elec_tot, im_net_tot, im_infra_tot, im_lcc6_val, im_lcc5_val, im_n_val = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    for i_s, (sid, site) in enumerate(s.iterrows()):
        sh = shift_multiplier(site["时段"], 12)
        pw = float(cfg["单台日均能耗"]) * sh / 2 * 365 * float(cfg["电价"]) / 10000
        cf = float(cfg["单台日均产能折算系数"]) * sh / 2
        best = None
        for pid in p.index[elig_df.loc[sid]]:
            min_n = max(1, int(np.ceil(site["最低负载"] / p.at[pid, "负载"])))
            need_n = max(min_n, int(np.ceil(site["任务量"] / (cf * p.at[pid, "产能"]))))
            if need_n > site["台数上限"]:
                continue
            ch = int(np.ceil(need_n / int(cfg["充电桩配比"])))
            j_p = p.index.get_loc(pid)
            op_vec = op_mat[:, j_p]
            inf = float(cfg["单站配套改造费"]) + ch * float(cfg["充电桩单价"])
            c6 = need_n * float(base_lcc6[pid]) + inf + float(disc6.sum()) * need_n * pw
            c5 = need_n * float(base_lcc5[pid]) + inf + float(disc5.sum()) * need_n * pw
            if best is None or c6 < best[0]:
                o1 = need_n * float(op_vec[0])
                o2 = need_n * float(op_vec[1])
                o3 = need_n * float(op_vec[2])
                best = (c6, c5, need_n, need_n * float(net27[pid]), inf, o1, o2, o3, need_n * pw)
        assert best is not None
        im_lcc6_val += best[0]
        im_lcc5_val += best[1]
        im_n_val += best[2]
        im_net_tot += best[3]
        im_infra_tot += best[4]
        im_op1 += best[5]
        im_op2 += best[6]
        im_op3 += best[7]
        im_elec_tot += best[8]
    im_y1_tot = im_net_tot + im_infra_tot + im_op1 + im_elec_tot
    im_3y_tot = im_y1_tot + im_op2 + im_elec_tot + im_op3 + im_elec_tot
    q3_diag = {
        "台数": im_n_val, "设备净支出": im_net_tot, "首年支出": im_y1_tot, "寿命成本": im_lcc6_val,
    }

    # 硬断言校验四问口径与已复算报告 100% 吻合
    assert abs(q3_diag["首年支出"] - 5671.35) < 0.05
    assert abs(q3_summary.at["推荐折中型", "寿命成本"] - 4692.37) < 0.05
    assert abs(q4_summary.at["基准滚动", "三年支出"] - 5983.34) < 0.05
    assert abs(q4_summary.at["基准滚动", "六年LCC"] - 6668.59) < 0.05

    q4_proc_cmp = pd.DataFrame([
        ["基准滚动（2027→2029，现行制度）", "60/28/13", q4_base.at[2029, "在役台数"], float(q4_base.at[2027, "设备净支出"]), float(q4_base.at[2027, "年度支出"]), q4_summary.at["基准滚动", "三年支出"], q4_summary.at["基准滚动", "六年LCC"], q4_summary.at["基准滚动", "五年LCC"], "全部满足"],
        ["2027 一次购齐（全达标最小 LCC）", f"{im_n_val}/0/0", im_n_val, im_net_tot, im_y1_tot, im_3y_tot, im_lcc6_val, im_lcc5_val, "超 2027 净采与总额红线"],
    ], columns=["采购模式", "逐年新增", "期末台数", "首年净支出", "首年总支出", "三年总支出", "六年LCC", "五年LCC", "预算合规性"])

    return {
        "p": p, "s": s, "cfg": cfg, "elig_df": elig_df,
        "q1_desc": desc, "q1_val": q1_val, "q1_ari": ari_arr,
        "q1_profile": q1_profile, "q1_scene": q1_scene, "q1_load_cmp": q1_load_cmp,
        "q1_single_ok": single_ok, "sites_q1": sites_q1,
        "q2_all": q2_all, "q2_weights": q2_weights,
        "q3_summary": q3_summary, "q3_scene": q3_scene_pct, "q3_vendor": q3_vendor,
        "q3_life": q3_life, "q3_stations": q3_stations, "q3_swaps": q3_swaps,
        "q3_diag": q3_diag,
        "q4_annual": q4_annual, "q4_base": q4_base, "q4_detail": q4_detail,
        "q4_summary": q4_summary, "q4_proc_cmp": q4_proc_cmp,
    }


class DocxTemplateBuilder:
    """克隆官方比赛模板并使用 lxml 直接构建规范 OOXML 文档。"""

    def __init__(self, template_path: Path):
        self.template_path = template_path
        self.entries = {}
        with zipfile.ZipFile(template_path, "r") as zin:
            for item in zin.infolist():
                if not item.is_dir():
                    self.entries[item.filename] = zin.read(item.filename)

        self.doc_tree = etree.fromstring(self.entries["word/document.xml"])
        self.body = self.doc_tree.find(w("body"))
        self.sect_pr = deepcopy(self.body.find(w("sectPr")))
        for child in list(self.body):
            self.body.remove(child)

        self.rels_tree = etree.fromstring(self.entries["word/_rels/document.xml.rels"])
        self.ct_tree = etree.fromstring(self.entries["[Content_Types].xml"])
        self.media_files = {}
        self.img_counter = 0
        self.docpr_id = 100
        self.bookmark_id = 1000

        # 注册 png 默认 MIME 类型
        has_png = any(
            el.tag == f"{{{CT_NS}}}Default" and el.get("Extension", "").lower() == "png"
            for el in self.ct_tree
        )
        if not has_png:
            el = etree.SubElement(self.ct_tree, f"{{{CT_NS}}}Default")
            el.set("Extension", "png")
            el.set("ContentType", "image/png")

    def _rpr(self, sz=24, bold=False, italic=False, color=None, vert=None, mono=False):
        rpr = etree.Element(w("rPr"))
        rf = etree.SubElement(rpr, w("rFonts"))
        latin = "Courier New" if mono else "Times New Roman"
        rf.set(w("ascii"), latin)
        rf.set(w("hAnsi"), latin)
        rf.set(w("eastAsia"), "宋体")
        rf.set(w("cs"), latin)
        if bold:
            etree.SubElement(rpr, w("b"))
        if italic:
            etree.SubElement(rpr, w("i"))
        if color:
            c = etree.SubElement(rpr, w("color"))
            c.set(w("val"), color)
        s1 = etree.SubElement(rpr, w("sz"))
        s1.set(w("val"), str(sz))
        s2 = etree.SubElement(rpr, w("szCs"))
        s2.set(w("val"), str(sz))
        if vert:
            va = etree.SubElement(rpr, w("vertAlign"))
            va.set(w("val"), vert)
        return rpr

    def _append_run(self, p, text, sz=24, bold=False, italic=False, color=None, vert=None, mono=False):
        if not text:
            return
        r = etree.SubElement(p, w("r"))
        r.append(self._rpr(sz=sz, bold=bold, italic=italic, color=color, vert=vert, mono=mono))
        t = etree.SubElement(r, w("t"))
        if text[0].isspace() or text[-1].isspace():
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = text

    def _append_internal_hyperlink(self, p, text, anchor, sz=24, superscript=False):
        """Append a clickable internal citation link."""
        hyperlink = etree.SubElement(p, w("hyperlink"))
        hyperlink.set(w("anchor"), anchor)
        hyperlink.set(w("history"), "1")
        r = etree.SubElement(hyperlink, w("r"))
        rpr = self._rpr(sz=sz, color="0000FF", vert="superscript" if superscript else None)
        underline = etree.SubElement(rpr, w("u"))
        underline.set(w("val"), "single")
        r.append(rpr)
        t = etree.SubElement(r, w("t"))
        t.text = text

    def reference_p(self, number, text, after=30):
        """Add a reference entry bookmarked as an internal-link target."""
        p = self._new_p(jc="both", first_line=0, before=0, after=after, line=240)
        bookmark_start = etree.SubElement(p, w("bookmarkStart"))
        bookmark_start.set(w("id"), str(self.bookmark_id))
        bookmark_start.set(w("name"), f"ref_{number}")
        self._append_run(p, f"[{number}]", sz=24)
        bookmark_end = etree.SubElement(p, w("bookmarkEnd"))
        bookmark_end.set(w("id"), str(self.bookmark_id))
        self.bookmark_id += 1
        self._append_run(p, f" {text}", sz=24)

    def _append_rich_text(self, p, text, sz=24, bold=False, color=None, mono=False):
        """支持 **加粗** 标记、自动去除反引号，并把行内 _{sub}/^{sup}/单符号下标转为标准 Word 上下标。"""
        text = text.replace("`", "")
        inline_math = re.compile(
            r"(\[[1-8]\]|_\{[^}]+\}|\^\{[^}]+\}|(?<![A-Za-z])(?:[A-Za-z]{1,2}|[ΣαβγμσρΔ])[_\^](?:[A-Za-z0-9+\-]+))"
        )

        def emit_inline(segment: str, is_b: bool):
            pos = 0
            for m in inline_math.finditer(segment):
                if m.start() > pos:
                    self._append_run(p, segment[pos:m.start()], sz=sz, bold=is_b, color=color, mono=mono)
                tok = m.group(0)
                if re.fullmatch(r"\[[1-8]\]", tok):
                    self._append_internal_hyperlink(
                        p, tok, f"ref_{tok[1:-1]}", sz=sz, superscript=True
                    )
                elif tok.startswith("_{") or tok.startswith("^{"):
                    self._append_run(
                        p, tok[2:-1], sz=sz, bold=is_b, color=color, mono=mono,
                        vert="subscript" if tok.startswith("_") else "superscript",
                    )
                else:
                    sep = "_" if "_" in tok else "^"
                    base, script = tok.split(sep, 1)
                    self._append_run(p, base, sz=sz, bold=is_b, color=color, mono=mono)
                    self._append_run(
                        p, script, sz=sz, bold=is_b, color=color, mono=mono,
                        vert="subscript" if sep == "_" else "superscript",
                    )
                pos = m.end()
            if pos < len(segment):
                self._append_run(p, segment[pos:], sz=sz, bold=is_b, color=color, mono=mono)

        for part in re.split(r"(\*\*[^*]+\*\*)", text):
            if not part:
                continue
            if part.startswith("**") and part.endswith("**"):
                emit_inline(part[2:-2], True)
            else:
                emit_inline(part, bold)

    def _append_math_runs(self, p, expr, sz=24):
        """解析 _{sub} 与 ^{sup} 生成规范 Word 上下标公式文本。"""
        pattern = re.compile(r"(_\{[^}]+\}|_[A-Za-z0-9]+|\^\{[^}]+\}|\^[A-Za-z0-9+\-]+)")
        pos = 0
        for m in pattern.finditer(expr):
            if m.start() > pos:
                self._append_run(p, expr[pos:m.start()], sz=sz)
            grp = m.group(0)
            is_sub = grp.startswith("_")
            inner = grp[2:-1] if grp[1] == "{" else grp[1:]
            self._append_run(p, inner, sz=sz, vert="subscript" if is_sub else "superscript")
            pos = m.end()
        if pos < len(expr):
            self._append_run(p, expr[pos:], sz=sz)

    def _new_p(self, jc="both", first_line=0, before=0, after=0, line=240, keep_next=False, outline=None, shd=None):
        p = etree.SubElement(self.body, w("p"))
        ppr = etree.SubElement(p, w("pPr"))
        if outline is not None:
            ol = etree.SubElement(ppr, w("outlineLvl"))
            ol.set(w("val"), str(outline))
        if keep_next:
            etree.SubElement(ppr, w("keepNext"))
        if shd:
            s = etree.SubElement(ppr, w("shd"))
            s.set(w("val"), "clear")
            s.set(w("color"), "auto")
            s.set(w("fill"), shd)
        sp = etree.SubElement(ppr, w("spacing"))
        sp.set(w("before"), str(before))
        sp.set(w("after"), str(after))
        sp.set(w("line"), str(line))
        sp.set(w("lineRule"), "auto")
        if first_line:
            ind = etree.SubElement(ppr, w("ind"))
            ind.set(w("firstLine"), str(first_line))
            ind.set(w("firstLineChars"), str(int(first_line / 240 * 100)))
        if jc:
            j = etree.SubElement(ppr, w("jc"))
            j.set(w("val"), jc)
        return p

    def page_break(self):
        p = etree.SubElement(self.body, w("p"))
        r = etree.SubElement(p, w("r"))
        br = etree.SubElement(r, w("br"))
        br.set(w("type"), "page")

    def title(self, text):
        p = self._new_p(jc="center", before=0, after=120, keep_next=True)
        self._append_run(p, text, sz=32, bold=True)

    def abstract_heading(self, text="摘要"):
        p = self._new_p(jc="center", before=80, after=80, keep_next=True)
        self._append_run(p, text, sz=28, bold=True)

    def h1(self, text):
        p = self._new_p(jc="left", before=180, after=80, keep_next=True, outline=0)
        self._append_run(p, text, sz=28, bold=True)

    def h2(self, text):
        p = self._new_p(jc="left", before=110, after=40, keep_next=True, outline=1)
        self._append_run(p, text, sz=24, bold=True)

    def body_p(self, text, indent=True, after=30):
        p = self._new_p(jc="both", first_line=(480 if indent else 0), before=0, after=after, line=240)
        self._append_rich_text(p, text, sz=24)

    def bullet_p(self, text):
        p = self._new_p(jc="both", first_line=480, before=0, after=25, line=240)
        self._append_rich_text(p, text, sz=24)

    def equation(self, expr: str, num: str):
        tbl = etree.SubElement(self.body, w("tbl"))
        tblpr = etree.SubElement(tbl, w("tblPr"))
        tw = etree.SubElement(tblpr, w("tblW"))
        tw.set(w("w"), "9070")
        tw.set(w("type"), "dxa")
        borders = etree.SubElement(tblpr, w("tblBorders"))
        for side in ["top", "left", "bottom", "right", "insideH", "insideV"]:
            b = etree.SubElement(borders, w(side))
            b.set(w("val"), "none")
        grid = etree.SubElement(tbl, w("tblGrid"))
        for cw in (7970, 1100):
            gc = etree.SubElement(grid, w("gridCol"))
            gc.set(w("w"), str(cw))
        tr = etree.SubElement(tbl, w("tr"))
        trpr = etree.SubElement(tr, w("trPr"))
        etree.SubElement(trpr, w("cantSplit"))
        for cw, align, is_num in [(7970, "center", False), (1100, "right", True)]:
            tc = etree.SubElement(tr, w("tc"))
            tcpr = etree.SubElement(tc, w("tcPr"))
            tcw = etree.SubElement(tcpr, w("tcW"))
            tcw.set(w("w"), str(cw))
            tcw.set(w("type"), "dxa")
            va = etree.SubElement(tcpr, w("vAlign"))
            va.set(w("val"), "center")
            p = etree.SubElement(tc, w("p"))
            ppr = etree.SubElement(p, w("pPr"))
            sp = etree.SubElement(ppr, w("spacing"))
            sp.set(w("before"), "40")
            sp.set(w("after"), "40")
            sp.set(w("line"), "240")
            j = etree.SubElement(ppr, w("jc"))
            j.set(w("val"), align)
            if is_num:
                self._append_run(p, num, sz=24)
            else:
                self._append_math_runs(p, expr, sz=24)

    def table_caption(self, text):
        p = self._new_p(jc="center", before=90, after=35, keep_next=True)
        self._append_run(p, text, sz=21, bold=True)

    def three_line_table(self, headers, rows, alignments=None, col_widths=None, font_sz=19, note=None):
        ncols = len(headers)
        total_w = 9070
        if col_widths is None:
            weights = []
            for ci in range(ncols):
                max_len = max([len(str(headers[ci]))] + [len(str(r[ci])) for r in rows[:20]])
                weights.append(max(4, min(28, max_len + 1)))
            wsum = sum(weights)
            col_widths = [int(total_w * wt / wsum) for wt in weights]
            col_widths[-1] += total_w - sum(col_widths)
        if alignments is None:
            alignments = ["left"] + ["right"] * (ncols - 1)

        tbl = etree.SubElement(self.body, w("tbl"))
        tblpr = etree.SubElement(tbl, w("tblPr"))
        tw = etree.SubElement(tblpr, w("tblW"))
        tw.set(w("w"), str(total_w))
        tw.set(w("type"), "dxa")
        jc_el = etree.SubElement(tblpr, w("jc"))
        jc_el.set(w("val"), "center")
        tmar = etree.SubElement(tblpr, w("tblCellMar"))
        for side, val in [("top", "35"), ("bottom", "35"), ("left", "65"), ("right", "65")]:
            m = etree.SubElement(tmar, w(side))
            m.set(w("w"), val)
            m.set(w("type"), "dxa")

        borders = etree.SubElement(tblpr, w("tblBorders"))
        for side, val, sz_b in [
            ("top", "single", "12"), ("bottom", "single", "12"),
            ("left", "none", None), ("right", "none", None),
            ("insideH", "none", None), ("insideV", "none", None),
        ]:
            b = etree.SubElement(borders, w(side))
            b.set(w("val"), val)
            if sz_b:
                b.set(w("sz"), sz_b)
                b.set(w("space"), "0")
                b.set(w("color"), "000000")

        grid = etree.SubElement(tbl, w("tblGrid"))
        for cw in col_widths:
            gc = etree.SubElement(grid, w("gridCol"))
            gc.set(w("w"), str(cw))

        def add_row(cells, is_header=False):
            tr = etree.SubElement(tbl, w("tr"))
            trpr = etree.SubElement(tr, w("trPr"))
            if is_header:
                etree.SubElement(trpr, w("tblHeader"))
            etree.SubElement(trpr, w("cantSplit"))
            for ci, val in enumerate(cells):
                tc = etree.SubElement(tr, w("tc"))
                tcpr = etree.SubElement(tc, w("tcPr"))
                tcw = etree.SubElement(tcpr, w("tcW"))
                tcw.set(w("w"), str(col_widths[ci]))
                tcw.set(w("type"), "dxa")
                if is_header:
                    tcb = etree.SubElement(tcpr, w("tcBorders"))
                    bot = etree.SubElement(tcb, w("bottom"))
                    bot.set(w("val"), "single")
                    bot.set(w("sz"), "6")
                    bot.set(w("space"), "0")
                    bot.set(w("color"), "000000")
                va = etree.SubElement(tcpr, w("vAlign"))
                va.set(w("val"), "center")
                p = etree.SubElement(tc, w("p"))
                ppr = etree.SubElement(p, w("pPr"))
                sp = etree.SubElement(ppr, w("spacing"))
                sp.set(w("before"), "0")
                sp.set(w("after"), "0")
                sp.set(w("line"), "220")
                j = etree.SubElement(ppr, w("jc"))
                j.set(w("val"), alignments[ci] if not is_header else ("left" if ci == 0 and alignments[ci] == "left" else "center"))
                self._append_rich_text(p, str(val), sz=font_sz, bold=is_header)

        add_row(headers, is_header=True)
        for row in rows:
            add_row(row, is_header=False)

        if note:
            p = self._new_p(jc="left", before=20, after=50, line=220)
            self._append_run(p, note, sz=18)
        else:
            p = self._new_p(jc="left", before=0, after=25, line=120)

    def add_figure(self, img_path: Path, caption: str, max_w_cm=13.5, max_h_cm=6.5):
        self.img_counter += 1
        self.docpr_id += 1
        media_name = f"fig_{self.img_counter}.png"
        rid = f"rIdFig{self.img_counter}"
        raw = img_path.read_bytes()
        self.media_files[f"word/media/{media_name}"] = raw

        rel = etree.SubElement(self.rels_tree, f"{{{REL_NS}}}Relationship")
        rel.set("Id", rid)
        rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
        rel.set("Target", f"media/{media_name}")

        with Image.open(img_path) as im:
            px_w, px_h = im.size
        emu_per_cm = 360000
        max_w_emu = max_w_cm * emu_per_cm
        max_h_emu = max_h_cm * emu_per_cm
        scale = min(max_w_emu / px_w, max_h_emu / px_h)
        cx = int(round(px_w * scale))
        cy = int(round(px_h * scale))

        p_img = self._new_p(jc="center", before=60, after=25, keep_next=True)
        r = etree.SubElement(p_img, w("r"))
        drawing = etree.SubElement(r, w("drawing"))
        inline = etree.SubElement(drawing, f"{{{WP_NS}}}inline", {"distT": "0", "distB": "0", "distL": "0", "distR": "0"})
        ext = etree.SubElement(inline, f"{{{WP_NS}}}extent", {"cx": str(cx), "cy": str(cy)})
        eff = etree.SubElement(inline, f"{{{WP_NS}}}effectExtent", {"l": "0", "t": "0", "r": "0", "b": "0"})
        docpr = etree.SubElement(inline, f"{{{WP_NS}}}docPr", {"id": str(self.docpr_id), "name": f"Picture {self.img_counter}"})
        cnv = etree.SubElement(inline, f"{{{WP_NS}}}cNvGraphicFramePr")
        etree.SubElement(cnv, f"{{{A_NS}}}graphicFrameLocks", {"noChangeAspect": "1"})
        graphic = etree.SubElement(inline, f"{{{A_NS}}}graphic")
        gdata = etree.SubElement(graphic, f"{{{A_NS}}}graphicData", {"uri": PIC_NS})
        pic = etree.SubElement(gdata, f"{{{PIC_NS}}}pic")
        nv = etree.SubElement(pic, f"{{{PIC_NS}}}nvPicPr")
        etree.SubElement(nv, f"{{{PIC_NS}}}cNvPr", {"id": str(self.docpr_id), "name": media_name})
        etree.SubElement(nv, f"{{{PIC_NS}}}cNvPicPr")
        blip_fill = etree.SubElement(pic, f"{{{PIC_NS}}}blipFill")
        blip = etree.SubElement(blip_fill, f"{{{A_NS}}}blip")
        blip.set(f"{{{R_NS}}}embed", rid)
        stretch = etree.SubElement(blip_fill, f"{{{A_NS}}}stretch")
        etree.SubElement(stretch, f"{{{A_NS}}}fillRect")
        sp_pr = etree.SubElement(pic, f"{{{PIC_NS}}}spPr")
        xfrm = etree.SubElement(sp_pr, f"{{{A_NS}}}xfrm")
        etree.SubElement(xfrm, f"{{{A_NS}}}off", {"x": "0", "y": "0"})
        etree.SubElement(xfrm, f"{{{A_NS}}}ext", {"cx": str(cx), "cy": str(cy)})
        prst = etree.SubElement(sp_pr, f"{{{A_NS}}}prstGeom", {"prst": "rect"})
        etree.SubElement(prst, f"{{{A_NS}}}avLst")

        p_cap = self._new_p(jc="center", before=0, after=65)
        self._append_run(p_cap, caption, sz=21, bold=True)

    def code_block(self, title_str: str, source_text: str):
        self.h2(title_str)
        for line in source_text.splitlines():
            p = self._new_p(jc="left", first_line=0, before=0, after=0, line=200, shd="F5F7F8")
            self._append_run(p, line if line else " ", sz=16, mono=True)

    def save(self, out_path: Path, paper_title: str):
        self.body.append(self.sect_pr)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # 脱敏并更新元数据
        core_xml = etree.fromstring(self.entries["docProps/core.xml"])
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for tag, val in [
            (f"{{{DC_NS}}}creator", ""),
            (f"{{{CP_NS}}}lastModifiedBy", ""),
            (f"{{{DC_NS}}}title", paper_title),
            (f"{{{DCT_NS}}}created", now_iso),
            (f"{{{DCT_NS}}}modified", now_iso),
            (f"{{{CP_NS}}}revision", "1"),
        ]:
            el = core_xml.find(tag)
            if el is not None:
                el.text = val

        clean_custom = (
            b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            b'<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/custom-properties"'
            b' xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"/>'
        )

        self.entries["word/document.xml"] = etree.tostring(self.doc_tree, xml_declaration=True, encoding="UTF-8", standalone="yes")
        self.entries["word/_rels/document.xml.rels"] = etree.tostring(self.rels_tree, xml_declaration=True, encoding="UTF-8", standalone="yes")
        self.entries["[Content_Types].xml"] = etree.tostring(self.ct_tree, xml_declaration=True, encoding="UTF-8", standalone="yes")
        self.entries["docProps/core.xml"] = etree.tostring(core_xml, xml_declaration=True, encoding="UTF-8", standalone="yes")
        self.entries["docProps/custom.xml"] = clean_custom
        self.entries.update(self.media_files)

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for name, payload in self.entries.items():
                zout.writestr(name, payload)


def build_paper():
    data = compute_paper_data()
    p, s, cfg = data["p"], data["s"], data["cfg"]
    q1_prof = data["q1_profile"]
    q1_scene = data["q1_scene"]
    q2_all = data["q2_all"]
    q3_sum = data["q3_summary"]
    q3_diag = data["q3_diag"]
    q3_swaps = data["q3_swaps"]
    q4_base = data["q4_base"]
    q4_sum = data["q4_summary"]

    doc = DocxTemplateBuilder(TEMPLATE_DOCX)

    # ===================== 第 1 页：题目、摘要、关键词 =====================
    doc.title(PAPER_TITLE)
    doc.abstract_heading("摘要")
    doc.body_p(
        f"围绕 H 市公共服务具身智能机器人示范应用的筛选、评价与 2027—2029 年分阶段采购决策，"
        f"本文依据更正版附件（`R044` 负载更正为 `200 kg`，适配阈值按原值乘以 `50`），构建“口径核验—分组聚类—组合赋权—多目标整数规划—滚动优化”全链路模型。"
    )
    doc.body_p(
        f"**问题一**中，构建 14 维分组等权 K-Means 模型（`K=3` 轮廓系数 `{data['q1_val'].at[3,'轮廓系数']:.3f}`，200 次 80% 抽样 ARI 均值 `{data['q1_ari'].mean():.3f}`），"
        f"将 48 款产品划分为**旗舰型（{int(q1_prof.at['旗舰型','款数'])} 款）**、**性价比主力（{int(q1_prof.at['性价比主力','款数'])} 款）**和**特种专用（{int(q1_prof.at['特种专用','款数'])} 款）**；"
        f"揭示单机严格负载仅 `{int(data['q1_single_ok'].sum())}/36` 站可行（上限 `16.78%`）而同站组合负载 `36/36` 站全可行，并披露附件 2 人工成本汇总 `2,792` vs 概览 `2,498` 万元的口径差异。"
    )
    doc.body_p(
        f"**问题二**中，将性能、经济、适配、安全与成熟度五维重归一化至 `[0, 100]` 后计算 CRITIC 并与政策权重等比融合，"
        f"得组合权重 **21.47%、24.12%、21.97%、17.36%、15.07%**。`R019`（`{q2_all.at['R019','总分']:.2f}`）、`R013`（`{q2_all.at['R013','总分']:.2f}`）、`R025`（`{q2_all.at['R025','总分']:.2f}`）位列前三，"
        f"10,000 次联合扰动下前 15 名平均保留 `14.61` 款；前 15 名共覆盖 `32/36` 站，故问题三、四面向全库比价以保障特种站需求。"
    )
    doc.body_p(
        f"**问题三**中，证明 2027 年一次购齐 100% 覆盖需 `{q3_diag['台数']}` 台、净采 `{q3_diag['设备净支出']:,.2f}` 万、首年 `{q3_diag['首年支出']:,.2f}` 万，突破预算红线。"
        f"采用 MILP 锚点与预算修复改进五目标 NSGA-II，给出成本效率型（`{q3_sum.at['成本效率型','覆盖率%']:.2f}%`）、"
        f"**推荐折中型**（`73` 台/`27` 站、覆盖 `{q3_sum.at['推荐折中型','覆盖率%']:.2f}%`、场景最低 `{q3_sum.at['推荐折中型','最低场景%']:.2f}%`、基尼系数 `{q3_sum.at['推荐折中型','基尼系数']:.3f}`、首年 `{q3_sum.at['推荐折中型','首年支出']:,.2f}` 万、六年 LCC `{q3_sum.at['推荐折中型','寿命成本']:,.2f}` 万，需换电 `13` 站 `{int(q3_swaps['需增配换电台数'].sum())}` 台）和覆盖优先型（MILP `{q3_sum.at['覆盖优先型','覆盖率%']:.2f}%`）。"
    )
    doc.body_p(
        f"**问题四**中，建立三年滚动 MILP，基准方案逐年新增 `60/28/13` 台（`101` 台），覆盖沿 `65.06%→89.34%→100.00%` 爬坡，"
        f"三年支出 `{q4_sum.at['基准滚动','三年支出']:,.2f}` 万元（六年 LCC `{q4_sum.at['基准滚动','六年LCC']:,.2f}` 万），较一次购齐省支出 `379.94` 万元且严守年度红线。"
        f"11 组情景（间隙 `≤0.0100%`）表明：无技术降价将迫使采购前移至 `68/33/0` 台（多支 `341.08` 万），单价受补贴封顶呈非对称冲击，2029 需求上冲 `+20%` 时增购至 `16` 台可守住 100% 覆盖。"
    )
    p_kw = doc._new_p(jc="both", first_line=0, before=40, after=0, line=240)
    doc._append_run(p_kw, "关键词：", sz=24, bold=True)
    doc._append_run(p_kw, "具身智能机器人；分组等权聚类；重归一化 CRITIC；多目标整数规划；NSGA-II；分阶段滚动采购", sz=24)
    doc.page_break()

    # ===================== 正文（第 2 页起） =====================
    # 第一部分
    doc.h1("一、问题重述与数据自洽性核验")
    doc.body_p(
        "面对《“具身智启未来”示范应用工程》涵盖 7 大典型公共服务场景、36 个示范站点与 48 款候选具身智能机器人产品（`R001—R048`），"
        "财政在 2027—2029 年安排 12,000 万元专项资金（每年可用额度均为 4,000 万元，设备净采购支出占比上限 85%，首年运维不超 900 万元），"
        "同时伴随技术迭代降价（2027—2029 年分别为 `0.95/0.88/0.80`）与购置补贴退坡（`30%/25%/15%`，单台上限 25 万元）。"
        "本文需依次解决四个递进问题：（1）产品价格—性能分组特征及七类场景需求压力与供给缺口；（2）融合政策导向与数据离散特征的综合评价与前 15 名短名单；（3）2027 年启动预算下的多目标采购—站点分配优化及配套核算；（4）多因素灵敏度分析、2027—2029 分阶段滚动采购方案及公共财政决策建议。"
    )
    doc.body_p(
        "建模前利用共享口径校验模块对新版《附件.xlsx》全部七张工作表执行结构与字段规则核查，核实结果与发现的三项关键数据口径特性汇总如下："
    )
    doc.table_caption("表 1-1  更正版附件核心数据口径核验与矛盾诊断汇总")
    doc.three_line_table(
        ["核验项目", "原始/概览口径", "本文统一复算口径", "对下游建模的影响说明"],
        [
            ["`R044` 额定负载", "附件 1 原录 74.7 kg", "按补充说明更正为 200 kg", "履带特种唯一超大负载机型；会拉伸线性极差负载分，聚类与评价中单列说明"],
            ["适配分阈值", "附件 2 原值 0.30—1.60", "乘以 50（15—80 分）与附件 3 比对", "修正量纲错位；经复核 36 站矩阵有效候选与阈值口径完全自洽"],
            ["站点负载口径", "单机负载≥站点最低负载", "主模型用组合负载；单机作保守对照", "单机口径仅 9/36 站可行（上限 16.78%）；多机并行组合口径下 36/36 站可行"],
            ["现有人工成本合计", "00-说明概览 2,498 万元", "附件 2 36 站实加 2,792 万元（差 294）", "按更正版明细逐站实加并与人力上涨系数、折现率匹配计算替岗收益上界"],
            ["危险与防护认证", "R5 强制防爆；IP 文本比对", "R5 与 R4 化工装置站均防爆；IP 拆两位整型比较", "避免文本字典序错判；确保高危化学/危化场景无安全降级风险"],
        ],
        alignments=["left", "left", "left", "left"],
        col_widths=[1650, 1950, 2350, 3120],
        font_sz=18,
    )

    # 第二部分
    doc.h1("二、模型假设与符号说明")
    doc.body_p("依据赛题字段字典与工程实际，给出以下基本假设，确保四问数学口径无缝衔接：")
    doc.bullet_p("**H1（任务可拆分与同站组合负载假设）**：同一站点的日均工作量可由同站配备的多台同型号机器人并行协同或轮换分批承担，因此站点最低负载要求体现为同站部署机群的额定负载之和 `ΣL_j x_{ij}≥L_i^{min}`；自由度、续航、定位精度、智能泛化分、IP 两位及防爆属不可拆分的本质能力门槛，单机必须全部达标。")
    doc.bullet_p("**H2（同站单型号部署假设）**：结合问题三与问题四现场运维及备件管理实际，每个部署站点至多采购一种型号产品（`Σ_j y_{ij}≤1`），避免多品牌混配导致的操作培训与维修复杂度上升。")
    doc.bullet_p("**H3（班次换算与日产能利用率）**：依据附件字段字典，以服务时段严格大于 12 小时或“24小时”作为双班（`b_i=2`），其余为单班（`b_i=1`）。附件标称日产能按双班口径给定，因此站点 i 单台实际有效日产能为 `0.92×(b_i/2)×c_j`，日均电费亦按 `(b_i/2)` 同比例折算；单机有效产能若在站点超出日均需求 `d_i`，富余能力不跨站调配。")
    doc.bullet_p("**H4（换电配套触发与成本边界）**：当所选机型满电续航严格低于站点日连续服务时长的一半（`E_j < T_i/2`）时，标记该站机器人须增配快充或备用换电包；充电桩按同站在役总台数 `⌈n_i/3⌉` 配置（6 万元/桩）且仅启用站支付一次 8 万元配套改造费。附件未提供换电包报价，因此不将其虚构为确定成本，而以首年预算余量反推可承受的含税到站单价上限，并进行条件可行性检验。")
    doc.bullet_p("**H5（全周期财政贴现口径）**：财政资金不结转跨年；设备于购置当期期初支付净购置与新增配套费，年度运维与电费于每年期末发生，按折现率 `r=5%`、运维年增 3%、质保期内运维减免 50%、设计寿命末期按购入毛价回收 10% 残值计入全寿命成本现值（LCC）。")

    doc.table_caption("表 2-1  主要符号与变量定义一览表")
    doc.three_line_table(
        ["符号", "物理或经济含义", "单位 / 取值范围"],
        [
            ["I, J, K, R", "站点集（|I|=36）、产品集（|J|=48）、场景集（|K|=7）、风险等级集", "i∈I, j∈J, k∈K"],
            ["I(k), J(i)", "第 k 类场景站点子集 I(k)⊆I；通过站点 i 硬门槛的产品子集 J(i)⊆J", "I(k)⊆I, J(i)⊆J"],
            ["d_i, d_{it}", "站点 i 在基准（问题三）或第 t 年情景下的日均任务需求量", "单/日"],
            ["L_j, E_j, c_j, P_j", "产品 j 的额定负载、续航时间、标称日产能与基准单价", "kg, h, 单/日, 万元"],
            ["L_i^{min}, U_i, T_i, b_i", "站点 i 最低负载要求、台数上限、服务时长（h）与班次系数", "kg, 台, h, {1, 2}"],
            ["A_{ij}", "技术准入示性矩阵：产品 j 是否通过站点 i 全部单机硬门槛与适配阈值", "{0, 1}"],
            ["x_{ij}, x_{ijt}", "第 i 站采购产品 j 的台数（问题三）或第 t 年新增采购台数（问题四）", "非负整数 Z_+"],
            ["y_{ij}, p_{it}", "站点 i 是否选定产品 j 的二元变量；第 t 年末第 i 站累计充电桩数", "{0,1}, Z_+"],
            ["q_i, q_{it}", "站点 i 实际有效日均任务完成量（不超过需求上限）", "单/日"],
            ["LCC, LCC^{(5)}", "6 年设计寿命（基准）与 5 年寿命情景下的财政全寿命成本现值", "万元"],
        ],
        alignments=["left", "left", "left"],
        col_widths=[1900, 5070, 2100],
        font_sz=18,
    )

    # 第三部分：问题一
    doc.h1("三、问题一：候选产品分层特征与场景需求缺口分析")
    doc.h2("3.1 48 款候选产品技术经济分布特征")
    doc.body_p(
        f"对 48 款产品 11 项数值特征统计（表 3-1）可见，单价跨度达 `{p['单价'].min():.1f}—{p['单价'].max():.1f}` 万元（极差 7.7 倍），均值 `70.50` 万元、中位数 `66.70` 万元；"
        f"标称日产能 `35—160` 单/日，TRL 成熟度 `6—9` 级（均值为 `8.17` 级）。需特别指出，经官方更正后 `R044` 额定负载由 `74.7 kg` 调整为 `200 kg`，其余 47 款均不超过 `73.3 kg`，成为典型的右上尾离群点（均值 `29.88 kg`，中位数 `23.45 kg`）。"
    )
    doc.table_caption("表 3-1  48 款候选具身智能机器人关键技术与经济参数描述性统计")
    q1_desc_rows = [
        [idx, row["单位"], f"{row['均值']:.2f}", f"{row['标准差']:.2f}", f"{row['最小']:.2f}", f"{row['中位数']:.2f}", f"{row['最大']:.2f}"]
        for idx, row in data["q1_desc"].iterrows()
    ]
    doc.three_line_table(
        ["指标名称", "单位", "均值", "标准差", "最小值", "中位数", "最大值"],
        q1_desc_rows,
        alignments=["left", "center", "right", "right", "right", "right", "right"],
        col_widths=[1900, 950, 1200, 1250, 1250, 1250, 1270],
        font_sz=18,
    )

    doc.h2("3.2 分组等权 K-Means 产品分层聚类与稳定性检验")
    doc.body_p(
        "为防止性能维度字段数量多（7 项）而在欧氏距离中天然主导经济、防护、防爆与成熟度维度，本文先对 14 个原始特征在各自分组内部做 Z-score 标准化（其中重复定位误差取负值确保越大越优），"
        "再按组内变量数 m_g 的平方根进行缩放，令五大属性组对类内总方差的边际权重严格均等；聚类主体采用 MacQueen 提出的 K-Means 方法[1]："
    )
    doc.equation("z_{jg}^{norm} = ((x_{jg} - μ_g) / σ_g) / √m_g ,   d^{2}(j, μ_c) = Σ_{g=1}^{5} || z_{jg}^{norm} - μ_{cg} ||^{2}", "(1)")
    doc.body_p(
        "将防爆认证（0/1）单列为独立组，以突出 R5 及化工高危场景的刚性壁垒。固定随机数种子 `2026`、`n_init=100` 对 `K=2—6` 开展聚类验证（表 3-2）。"
        f"虽然内部指标轮廓系数随 K 增大略有上升，但题意明确要求分为三类业务定位；按照 Rousseeuw 的轮廓系数定义[2]，`K=3` 时轮廓系数为 `{data['q1_val'].at[3,'轮廓系数']:.3f}`。"
        f"经 200 次 80% 无放回子样本重采样计算 Hubert—Arabie 调整兰德指数（ARI）[3]，均值达 `{data['q1_ari'].mean():.3f}`（5%—95% 分位区间 `{np.quantile(data['q1_ari'],0.05):.3f}—{np.quantile(data['q1_ari'],0.95):.3f}`），表明三分群结构具备良好稳定性。"
    )
    doc.table_caption("表 3-2  聚类数 K=2—6 内部有效性指标对比")
    doc.three_line_table(
        ["聚类数 K", "轮廓系数（Silhouette）", "Calinski–Harabasz 指数", "Davies–Bouldin 指数"],
        [[str(int(k)), f"{r['轮廓系数']:.3f}", f"{r['CH指数']:.2f}", f"{r['DB指数']:.3f}"] for k, r in data["q1_val"].iterrows()],
        alignments=["center", "right", "right", "right"],
        col_widths=[1800, 2400, 2500, 2370],
        font_sz=18,
    )
    doc.add_figure(FIG_DIR / "图1_1_价格性能分层散点图.png", "图 1-1  48 款机器人单价与通用性能分（7 项均值）散点分层图")
    doc.add_figure(FIG_DIR / "图1_2_聚类数轮廓系数对比.png", "图 1-2  不同聚类数 K 下的轮廓系数变化轨迹")

    doc.body_p(
        f"依聚类中心进行事后语义解释（表 3-3）：**旗舰型（26 款）**以均价 `68.00` 万元提供最高均值性能（`52.75` 分）与最高产能（`125.00` 单/日），单位价格产能比达 `1.84` 单/万元；"
        f"**性价比主力（17 款）**均价最低（`57.68` 万元），单价分布跨 `20.3—111.5` 万元，产能/均价为 `1.36` 单/万元，适合高密度轻量级日常任务；"
        f"**特种专用（5 款）**囊括全库全部 5 款防爆认证机型（`R044—R048` 履带特种），均价高达 `127.46` 万元、均负载 `84.50 kg`，专司 R4/R5 危险作业。"
    )
    doc.table_caption("表 3-3  三类聚类产品群核心画像对照")
    doc.three_line_table(
        ["产品群", "款数", "均价(万)", "均性能分", "均负载(kg)", "均续航(h)", "均泛化", "均产能", "防爆款", "产能/均价"],
        [
            [idx, int(r["款数"]), f"{r['均价']:.2f}", f"{r['均性能分']:.2f}", f"{r['均负载']:.2f}",
             f"{r['均续航']:.2f}", f"{r['均泛化']:.1f}", f"{r['均产能']:.1f}", int(r["防爆款数"]), f"{r['标称产能/均价']:.2f}"]
            for idx, r in q1_prof.iterrows()
        ],
        alignments=["left"] + ["right"] * 9,
        font_sz=18,
    )

    doc.h2("3.3 七类场景需求结构与单机/组合负载缺口对照")
    doc.body_p(
        f"36 个站点日均总任务量 `2,467` 单/日，其中**酒店商超服务**占 `43.21%`（`1,066` 单/日，7 站），**养老陪护**占 `17.15%`（`423` 单/日），"
        f"而**应急救援**仅占 `3.08%`（`76` 单/日）却全部集中于 R4/R5 高危等级。"
        f"逐站联合核验单机硬门槛（可接受机型、DOF、续航、精度、泛化、适配分 `≥50×阈值`、IP 两位、TRL 及防爆）并对比负载口径后发现（表 3-4 与表 3-5）："
        f"若强行要求单台机器人独立满足站点最低负载，全市仅 `9/36` 站可行（可行站点任务量 `414` 单/日，覆盖上限被锁死在 `16.78%`），27 站因无足够高负载的非特种轻型机而直接受阻；"
        f"而在更符合工程协作的**同站组合负载**口径下，全部 `36/36` 站均具备至少 `3` 款合规候选机型，理论上任务缺口下界均为 `0` 单/日。"
        f"按初筛强度（任务量÷初筛并集款数）排序，**酒店商超服务（41.00）**、**养老陪护（11.13）**和**医疗辅助（8.52）**供给压力位居前三位；而经复核后，**应急救援**全场景仅 `8` 款合规且单站最少仅 `3` 款（`S031/S032` 等），供应链议价空间最窄。"
    )
    doc.table_caption("表 3-4  七类场景需求规模、候选并集及供给压力汇总")
    doc.three_line_table(
        ["场景类别", "站数", "任务量", "占比(%)", "人力", "人工成本", "高危站", "初筛并集", "复核并集", "单站最少", "初筛强度", "缺口下界"],
        [
            [idx, int(r["站数"]), int(r["任务量"]), f"{r['占比%']:.2f}", int(r["人力"]), int(r["人工成本"]),
             int(r["R4/R5站数"]), int(r["初筛并集"]), int(r["复核并集"]), int(r["单站最少"]), f"{r['初筛强度']:.1f}", int(r["缺口下界"])]
            for idx, r in q1_scene.sort_values("初筛强度", ascending=False).iterrows()
        ],
        alignments=["left"] + ["right"] * 11,
        font_sz=17,
    )
    doc.table_caption("表 3-5  两种负载约束口径下的全市技术可达性对照")
    doc.three_line_table(
        list(data["q1_load_cmp"].columns),
        [[r["负载口径"], r["可行站数"], r["无可行站数"], f"{r['可行任务量']:,.0f}", f"{r['可行覆盖上限%']:.2f}%"] for _, r in data["q1_load_cmp"].iterrows()],
        alignments=["left", "right", "right", "right", "right"],
        col_widths=[3000, 1300, 1300, 1600, 1870],
        font_sz=18,
    )
    doc.add_figure(FIG_DIR / "图1_3_七类场景任务与供给压力.png", "图 1-3  七类场景日均任务总量与按初筛机型数计算的供给压力对比")

    # 第四部分：问题二
    doc.h1("四、问题二：政策—重归一化 CRITIC 组合赋权与短名单")
    doc.h2("4.1 五维评价指标与重归一化 CRITIC 纠偏原理")
    doc.body_p(
        "为全面刻画候选产品的示范推广潜力，构建五个一级维度（均为 `0—100` 正向计分）：**性能**（自由度、负载、速度、续航、负向定位误差、泛化 6 项极差得分均分）、"
        "**经济**（40% 负向单价+40% 负向年运维+20% 质保极差得分）、**适配**（按 7 类场景等权平均各场景下满足全门槛站点占比×100）、"
        "**安全**（R1—R5 五级 IP 防尘/防水两位与 R5 强制防爆满足率×100）及**成熟度**（TRL 极差得分）。"
    )
    doc.body_p(
        "若直接在五维原始得分 `A_{jd}` 上计算 CRITIC 客观权重，由于“性能”是 6 个细分变量的均值（样本标准差被均值平抑为较小值），而“成熟度（TRL）”为单变量极差（取值仅 `{0, 33.33, 66.67, 100}`，标准差高达 `34.2`），"
        "将导致**合成维度方差压缩偏差**——原始尺度 CRITIC 赋予成熟度高达 `25.15%` 的畸高权重而将性能压低至 `10.17%`（表 4-1）。依据 Diakoulaki 等提出的 CRITIC 信息量定义[4]，本文在计算客观权重前先对五维一级得分进行极差重归一化至 `[0, 100]`："
    )
    doc.equation("A_{jd}^{*} = 100 · (A_{jd} - min_k A_{kd}) / (max_k A_{kd} - min_k A_{kd}),   C_d = σ_d^{*} Σ_{l=1}^{5} (1 - r_{dl}^{*}),   w_d^{CRITIC} = C_d / Σ_{l=1}^{5} C_l", "(2)")
    doc.body_p(
        "随后将表征示范工程顶层战略导向的政策偏好权重 `w^{policy} = (30%, 20%, 25%, 15%, 10%)` 与重归一化 CRITIC 权重等比例融合："
    )
    doc.equation("w_d = 0.5 · w_d^{policy} + 0.5 · w_d^{CRITIC},   S_j = Σ_{d=1}^{5} w_d · A_{jd}", "(3)")
    doc.body_p(
        "融合后组合权重为**性能 21.47%、经济 24.12%、适配 21.97%、安全 17.36%、成熟度 15.07%**，既消除了单变量极差对综合得分的失真放大，又守住了性能、适配与经济效率均衡。"
    )
    doc.table_caption("表 4-1  四种赋权方案下五维权重对比（%）")
    doc.three_line_table(
        list(data["q2_weights"].columns),
        [[r["权重方案"], f"{r['性能(%)']:.2f}", f"{r['经济(%)']:.2f}", f"{r['适配(%)']:.2f}", f"{r['安全(%)']:.2f}", f"{r['成熟度(%)']:.2f}"]
         for _, r in data["q2_weights"].iterrows()],
        alignments=["left", "right", "right", "right", "right", "right"],
        col_widths=[2870, 1240, 1240, 1240, 1240, 1240],
        font_sz=18,
    )

    doc.h2("4.2 综合排名前 15 名短名单与多维扰动鲁棒性检验")
    doc.body_p(
        "主模型评价显示，全库 48 款中有 45 款至少通过 1 个站点的全门槛校验，**前 15 名短名单全部拥有 ≥10 个可匹配站点**（表 4-2）。"
        f"`R019`（WA-107 轮式双臂）以 `{q2_all.at['R019','总分']:.2f}` 分居首，`R013`（`{q2_all.at['R013','总分']:.2f}`）与 `R025`（`{q2_all.at['R025','总分']:.2f}`）紧随其后，"
        "主要得益于 29 站高适配、TRL=9 及稳健的经济性。第 1—13 名在 10,000 次 `U(0.8, 1.2)` 联合权重随机扰动与 32 组 `±20%` 端点极限测试中入围前 15 频率均为 **100.00%**；"
        "`R019` 占首位频率 `79.76%`、`R013` 占 `20.24%`，前 15 名平均保留 `14.61` 款（最极端端点亦保留 `13/15` 款），名单排序高度稳健。"
    )
    doc.table_caption("表 4-2  综合评价前 15 名候选产品得分、可部署站数及扰动名次区间")
    q2_top15 = q2_all.head(15)
    doc.three_line_table(
        ["名次", "编号", "型号", "机型", "性能", "经济", "适配", "安全", "成熟度", "总分", "通过站", "入围率%", "名次区间"],
        [
            [int(r["名次"]), pid, r["型号"], r["机型"], f"{r['性能']:.1f}", f"{r['经济']:.1f}", f"{r['适配']:.1f}",
             f"{r['安全']:.1f}", f"{r['成熟度']:.1f}", f"{r['总分']:.2f}", int(r["通过站数"]), f"{r['入围频率%']:.1f}", f"{int(r['最好名次'])}–{int(r['最差名次'])}"]
            for pid, r in q2_top15.iterrows()
        ],
        alignments=["center", "center", "left", "center", "right", "right", "right", "right", "right", "right", "right", "right", "center"],
        font_sz=17,
    )
    doc.add_figure(FIG_DIR / "图2_1_前15名五维加权得分构成.png", "图 2-1  综合排名前 15 名候选产品的五维加权得分构成")
    doc.add_figure(FIG_DIR / "图2_2_前15名权重扰动名次区间.png", "图 2-2  10,000 次 U(0.8, 1.2) 权重扰动下前 15 名名次区间（菱形为基准名次）")
    doc.body_p(
        "**对问题三、四的衔接说明**：尽管前 15 名已全部可用，但短名单以通用轮式双臂、四足和轮式单臂为主，未能覆盖 `S004`（经开区化工装置区 R4 需防爆）、`S031/S032`（R5 应急救援需履带高防爆）及 `S030`（政务接待限双足人形）等 4 个特种站点（合计可匹配 `32/36` 站）。"
        "因此，短名单适合作为通用场景重点尽调库，而在问题三和问题四的系统优化模型中必须面向全库 48 款合格产品比价，将排序第 18—29 位的防爆特种及双足机型纳入决策域以确保高危与专类场景不缺位。"
    )

    # 第五部分：问题三
    doc.h1("五、问题三：2027 年预算约束下的多目标采购与站点分配优化")
    doc.h2("5.1 多目标整数规划模型建立")
    doc.body_p(
        "令整数决策变量 `x_{ij}∈Z_+` 为站点 i 采购产品 j 的台数，二元变量 `y_{ij}∈{0,1}` 为站点 i 是否选配产品 j，`n_i = Σ_j x_{ij}`，`p_i = ⌈n_i/3⌉` 为站点充电桩数，"
        "`z_i ∈ {0, 1}` 指示站点 i 是否启用（`n_i ≥ 1`）。问题三在 2027 年初一次性购置并当年投运，建立如下五目标混合整数规划："
    )
    doc.equation("max f_1 = Σ_{i∈I} q_i ,   max f_2 = Σ_{i∈I} h_i · (q_i / d_i),   max f_3 = Σ_{i∈R4∪R5} q_i / Σ_{i∈R4∪R5} d_i", "(4)")
    doc.equation("min f_4 = LCC(x, z, p),   min f_5 = σ( { (Σ_{i∈I(k)} q_i) / (Σ_{i∈I(k)} d_i) }_{k∈K} )", "(5)")
    doc.body_p("约束条件严格刻画技术准入、组合负载、单站单型号、有效产出上限、充电配套与首年三重财政红线（记站点 i 合格产品集为 J(i) = {j∈J : A_{ij} = 1}）：")
    doc.equation("Σ_{j∈J(i)} y_{ij} ≤ 1,   x_{ij} ≤ U_i · y_{ij}  (∀i∈I, j∈J(i)),   x_{ij} = 0  (j∉J(i))", "(6)")
    doc.equation("Σ_{j∈J} L_j x_{ij} ≥ L_i^{min} · z_i,   q_i ≤ d_i,   q_i ≤ 0.92 · (b_i / 2) Σ_{j∈J} c_j x_{ij},   3 p_i ≥ n_i", "(7)")
    doc.equation("Net(x) = Σ_{i,j} (0.95 P_j - min(0.30×0.95 P_j, 25)) x_{ij} ≤ 3400", "(8)")
    doc.equation("OM_1(x, p) ≤ 900,   Spend_1(x, z, p) = Net(x) + 8 Σ_i z_i + 6 Σ_i p_i + OM_1(x, p) + Elec_1(x) ≤ 4000", "(9)")
    doc.body_p(
        "其中全寿命成本现值 `LCC` 计入购置净支、新增改造与充电桩建造费、未来 6 年折现的设备年度运维费（质保内减免 50%，年增 3%）、年度运行电费并扣减第 6 年末 10% 残值现值。"
    )

    doc.h2("5.2 2027 年全覆盖预算不可行性诊断与 MILP 锚定 NSGA-II 求解")
    doc.body_p(
        f"**预算不可行性精确诊断**：在单站单型号约束下分别对 36 个站点独立求解满足 100% 日均任务需求的最小全寿命成本组合并加总，得出 2027 年实现 36 站 100% 覆盖至少需要采购 **`{q3_diag['台数']}` 台**、"
        f"设备净采购支出 **`{q3_diag['设备净支出']:,.2f}` 万元**（超出 `3,400` 万元净采上限 `1,394.20` 万元）、首年财政总支出 **`{q3_diag['首年支出']:,.2f}` 万元**（超出 `4,000` 万元年度额度 `1,671.35` 万元）、"
        f"六年 LCC 现值 **`{q3_diag['寿命成本']:,.2f}` 万元**。因此单靠 2027 年预算无法一步全覆盖，最大预算覆盖上限仅为 `{q3_sum.at['覆盖优先型','覆盖率%']:.2f}%`（由 MILP 精确求解至相对间隙 `0.00%`）。"
    )
    doc.body_p(
        "为高效刻画 5 目标权衡前沿，首先在各站点消除性能/负载相同且全期成本劣化的严格被支配方案（同步核对换电台数与适配分不劣），随后以 Deb 等提出的 NSGA-II[5] 为主体，构造**MILP 锚点+预算修复 NSGA-II** 算法："
        "先以不同场景下限与总覆盖要求通过 MILP 求解 8 个高精度锚点并与单站极大覆盖解共同注入初始种群（规模 `180`、迭代 `220` 代）；对遗传交叉变异后的每条染色体实施顺序减台修复直至同时满足净采 `3,400`、运维 `900` 与总额 `4,000` 万元约束，并用容量 260 的非支配外部档案完整保存可行非支配前沿。"
    )

    doc.h2("5.3 三套代表方案比选、空间部署与换电配套清单")
    doc.body_p(
        "从可执行准入前沿（七类场景均 ≥45%、R4/R5 高危 100%、全市 ≥60%）中提炼**成本效率型**（覆盖量/LCC 最高）、**推荐折中型**（五目标标准化理想距离最小且场景均≥60%）"
        "并与 MILP 精确上界**覆盖优先型**并列对照（表 5-1）。与成本效率型相比，**推荐折中型**配置 `73` 台机器于 `27` 个站点，覆盖提升 `3.15` 个百分点至 `80.00%`（`1,973.6` 单/日），"
        f"可替代人力增至 `185.01` 人，同时场景覆盖率标准差由 `19.66 pp` 锐降至 **`{q3_sum.at['推荐折中型','场景标准差pp']:.2f} pp`**（基尼系数 **`{q3_sum.at['推荐折中型','基尼系数']:.3f}`**，最低场景（养老陪护）亦达 **`{q3_sum.at['推荐折中型','最低场景%']:.2f}%`**），彻底消除了“工业与商超饱和而养老仅半覆盖”的结构失衡；同时较覆盖优先型节省首年财政 `{q3_sum.at['覆盖优先型','首年支出']-q3_sum.at['推荐折中型','首年支出']:.2f}` 万元，留出 `{4000-q3_sum.at['推荐折中型','首年支出']:.2f}` 万元预算缓冲。"
    )
    doc.table_caption("表 5-1  2027 年三套代表性采购方案综合技术经济指标对比")
    doc.three_line_table(
        ["指标名称", "成本效率型（NSGA-II）", "推荐折中型（NSGA-II）", "覆盖优先型（MILP 0.00% 间隙）"],
        [
            ["总台数 / 启用站数 / 充电桩", f"{int(q3_sum.at['成本效率型','台数'])} / {int(q3_sum.at['成本效率型','投放站数'])} / {int(q3_sum.at['成本效率型','充电桩'])}", f"{int(q3_sum.at['推荐折中型','台数'])} / {int(q3_sum.at['推荐折中型','投放站数'])} / {int(q3_sum.at['推荐折中型','充电桩'])}", f"{int(q3_sum.at['覆盖优先型','台数'])} / {int(q3_sum.at['覆盖优先型','投放站数'])} / {int(q3_sum.at['覆盖优先型','充电桩'])}"],
            ["日均完成任务（单/日）及覆盖率", f"{q3_sum.at['成本效率型','任务覆盖']:,.1f} ({q3_sum.at['成本效率型','覆盖率%']:.2f}%)", f"{q3_sum.at['推荐折中型','任务覆盖']:,.1f} ({q3_sum.at['推荐折中型','覆盖率%']:.2f}%)", f"{q3_sum.at['覆盖优先型','任务覆盖']:,.1f} ({q3_sum.at['覆盖优先型','覆盖率%']:.2f}%)"],
            ["可替代人力当量（人）", f"{q3_sum.at['成本效率型','替代人力']:.2f}", f"{q3_sum.at['推荐折中型','替代人力']:.2f}", f"{q3_sum.at['覆盖优先型','替代人力']:.2f}"],
            ["R4/R5 高危场景覆盖率（%）", "100.00%", "100.00%", "100.00%"],
            ["场景覆盖标准差(pp) / 基尼系数", f"{q3_sum.at['成本效率型','场景标准差pp']:.2f} / {q3_sum.at['成本效率型','基尼系数']:.3f}", f"{q3_sum.at['推荐折中型','场景标准差pp']:.2f} / {q3_sum.at['推荐折中型','基尼系数']:.3f}", f"{q3_sum.at['覆盖优先型','场景标准差pp']:.2f} / {q3_sum.at['覆盖优先型','基尼系数']:.3f}"],
            ["七类场景最低覆盖率（%）", f"{q3_sum.at['成本效率型','最低场景%']:.2f}%", f"{q3_sum.at['推荐折中型','最低场景%']:.2f}%", f"{q3_sum.at['覆盖优先型','最低场景%']:.2f}%"],
            ["设备净采购 / 首年配套（万元）", f"{q3_sum.at['成本效率型','设备净支出']:,.2f} / {q3_sum.at['成本效率型','配套']:,.1f}", f"{q3_sum.at['推荐折中型','设备净支出']:,.2f} / {q3_sum.at['推荐折中型','配套']:,.1f}", f"{q3_sum.at['覆盖优先型','设备净支出']:,.2f} / {q3_sum.at['覆盖优先型','配套']:,.1f}"],
            ["首年财政总支出（万元）", f"{q3_sum.at['成本效率型','首年支出']:,.2f}", f"{q3_sum.at['推荐折中型','首年支出']:,.2f}", f"{q3_sum.at['覆盖优先型','首年支出']:,.2f}"],
            ["三年累计财政支出（万元）", f"{q3_sum.at['成本效率型','三年支出']:,.2f}", f"{q3_sum.at['推荐折中型','三年支出']:,.2f}", f"{q3_sum.at['覆盖优先型','三年支出']:,.2f}"],
            ["六年寿命成本现值（5年对照）", f"{q3_sum.at['成本效率型','寿命成本']:,.2f} ({q3_sum.at['成本效率型','五年寿命成本']:,.2f})", f"{q3_sum.at['推荐折中型','寿命成本']:,.2f} ({q3_sum.at['推荐折中型','五年寿命成本']:,.2f})", f"{q3_sum.at['覆盖优先型','寿命成本']:,.2f} ({q3_sum.at['覆盖优先型','五年寿命成本']:,.2f})"],
        ],
        alignments=["left", "right", "right", "right"],
        col_widths=[2770, 2100, 2100, 2100],
        font_sz=18,
    )
    doc.add_figure(FIG_DIR / "图3_1_Pareto前沿与代表方案.png", "图 3-1  NSGA-II 五目标非支配前沿投影与三套代表方案位置")
    doc.add_figure(FIG_DIR / "图3_3_NSGA2迭代收敛曲线.png", "图 3-2  带 MILP 锚点的 NSGA-II 迭代收敛轨迹")

    doc.table_caption("表 5-2  三套代表方案在七类应用场景的覆盖率（%）对比")
    doc.three_line_table(
        ["场景类别", "需求(单/日)", "成本效率型(%)", "推荐折中型(%)", "覆盖优先型(%)", "推荐方案与 85% 考核差(pp)"],
        [
            [idx, int(r["日均需求"]), f"{r['成本效率型']:.2f}", f"{r['推荐折中型']:.2f}", f"{r['覆盖优先型']:.2f}",
             f"{r['推荐折中型']-85:+.2f}" if r["推荐折中型"] < 85 else "已达标"]
            for idx, r in data["q3_scene"].iterrows()
        ],
        alignments=["left", "right", "right", "right", "right", "right"],
        font_sz=18,
    )
    doc.add_figure(FIG_DIR / "图3_2_三套方案七类场景覆盖率.png", "图 3-3  三套代表方案在七类应用场景的覆盖率分布")
    doc.add_figure(FIG_DIR / "图3_4_H市36站点空间部署示意图.png", "图 3-4  推荐折中型在 H 市 36 个站点的 WGS-84 空间部署格局")

    doc.body_p(
        f"从供应链结构看（表 5-4），推荐折中型采购涉及 {len(data['q3_vendor'])} 家厂商，集中度前三为 **`M03`（25 台，34.25%）**、**`M02`（20 台，27.40%）**、**`M07`（8 台，10.96%）**，"
        "招标阶段可对核心供应商设置交期履约与驻场备件惩罚条款。从站点布局与续航核查看（图 3-4），27 个已投放站涵盖经开区、临港新区、高新区等全城高危节点，"
        f"仅 9 个非高危中低负荷站延后至 2028—2029 补齐；共有 **`{len(q3_swaps)}` 站、`{int(q3_swaps['需增配换电台数'].sum())}` 套**长服务时段（`16—24 h`）机器人续航严格小于服务时长的一半而须增配快充或备用换电包。"
        f"附件未给出换电配套报价，故不能无条件断言预算可行。推荐方案首年支出为 `{q3_sum.at['推荐折中型','首年支出']:,.2f}` 万元，相对 4,000 万元红线余量为 `{4000-q3_sum.at['推荐折中型','首年支出']:,.2f}` 万元；"
        f"若全部 `{int(q3_swaps['需增配换电台数'].sum())}` 套均在首年购置，则含税到站均价上限为 **`{(4000-q3_sum.at['推荐折中型','首年支出'])/q3_swaps['需增配换电台数'].sum():.2f}` 万元/套**。只有实际中标价不超过该阈值时，推荐方案才保持首年总预算可行；超出部分须通过减少首批部署、单列配套资金或跨年采购消化。"
    )
    swap_units = int(q3_swaps["需增配换电台数"].sum())
    swap_headroom = 4000 - q3_sum.at["推荐折中型", "首年支出"]
    doc.table_caption("表 5-3  推荐折中型换电配套单价敏感性与首年预算条件")
    doc.three_line_table(
        ["换电配套含税单价", f"{swap_units} 套合计", "计入后首年支出", "距 4,000 万元红线", "预算判定"],
        [
            ["5.00 万元/套", f"{swap_units*5:,.2f}", f"{q3_sum.at['推荐折中型','首年支出']+swap_units*5:,.2f}", f"{swap_headroom-swap_units*5:,.2f}", "可行"],
            [f"{swap_headroom/swap_units:.2f} 万元/套", f"{swap_headroom:,.2f}", "4,000.00", "0.00", "临界可行"],
            ["10.00 万元/套", f"{swap_units*10:,.2f}", f"{q3_sum.at['推荐折中型','首年支出']+swap_units*10:,.2f}", f"{swap_headroom-swap_units*10:,.2f}", "不可行"],
        ],
        alignments=["center", "right", "right", "right", "center"],
        font_sz=18,
    )
    doc.table_caption("表 5-4  推荐折中型供应商采购集中度统计（前 6 家）")
    doc.three_line_table(
        ["厂商", "中选产品", "采购台数", "台数占比(%)", "净采购额(万元)", "净采购占比(%)"],
        [[idx, r["产品编号"], int(r["台数"]), f"{r['台数占比%']:.2f}", f"{r['设备净支出']:,.2f}", f"{r['净采购占比%']:.2f}"]
         for idx, r in data["q3_vendor"].head(6).iterrows()],
        alignments=["center", "left", "right", "right", "right", "right"],
        font_sz=18,
    )

    # 第六部分：问题四
    doc.h1("六、问题四：多因素灵敏度分析、滚动采购决策与政策建议")
    doc.h2("6.1 2027—2029 三阶段滚动 MILP 模型构建")
    doc.body_p(
        "记 `x_{ijt}∈Z_+` 为站点 i 在第 t∈{1,2,3} 年（对应 2027—2029）新增采购产品 j 的台数，累计在役台数 `X_{ijt} = Σ_{τ=1}^{t} x_{ijτ}`，"
        "`n_{it} = Σ_j X_{ijt}`，`z_{it} ∈ {0,1}` 为站启用状态，累计充电桩 `p_{it} ≥ n_{it}/3`。在延续同站单型号与组合负载的前提下，构建以三年采购机器全寿命成本现值极小化为目标的动态滚动混合整数规划："
    )
    doc.equation("min Σ_{t=1}^{3} (1+r)^{-(t-1)} · [Net_t(x_t) + 8 Δz_t + 6 Δp_t + Σ_{a=0}^{L-1} (1+r)^{-(a+1)} OM_{t,a}(x_t) + Σ_{a=0}^{L-1} (1+r)^{-(a+1)} Elec_t(x_t) - RV_t(x_t)]", "(10)")
    doc.body_p("其中分阶段服务水平约束按年度递进强化（各年 R4/R5 均要求 100% 覆盖），同时各年财政严格受年度净采 `≤3,400` 万元、首年运维 `≤900` 万元及年度总支出 `≤4,000` 万元红线约束：")
    doc.equation("Σ_{i∈I} q_{i1} ≥ 0.65 Σ_{i∈I} d_{i1} ,   Σ_{i∈I(k)} q_{i1} ≥ 0.50 Σ_{i∈I(k)} d_{i1}  (∀k∈K, t=2027)", "(11)")
    doc.equation("Σ_{i∈I(k)} q_{i2} ≥ min(0.85, ρ_k^{max}) Σ_{i∈I(k)} d_{i2}  (∀k∈K, t=2028),   q_{i3} = d_{i3}  (∀i∈I, t=2029)", "(12)")
    doc.body_p("在利用固定 `y_{ij}` 与 `z_{it}` 对单站产能和最低负载紧化 Big-M 上界后，全部 11 组情景使用 HiGHS 求解器[6]求解至相对最优间隙 `≤0.0100%`。为避免连续求解造成内存累积，各情景在独立进程中求解后统一汇总。")

    doc.h2("6.2 基准滚动采购路径及与一次性购齐方案对照")
    doc.body_p(
        f"**基准滚动方案**按 **`60 / 28 / 13` 台**三批次投放（合计 `101` 台、`43` 个充电桩及期末 `40` 台次换电包），部署站数由 `21→32→36` 站推进，全市覆盖率沿 **`65.06% → 89.34% → 100.00%`** 平滑爬坡（表 6-1 与图 4-1）。"
        f"各年总支出依次为 `{q4_base.at[2027,'年度支出']:,.2f}`、`{q4_base.at[2028,'年度支出']:,.2f}`、`{q4_base.at[2029,'年度支出']:,.2f}` 万元（三年总计 `{q4_sum.at['基准滚动','三年支出']:,.2f}` 万元，六年 LCC **`{q4_sum.at['基准滚动','六年LCC']:,.2f}` 万元**），全周期远低于 12,000 万元总额与各年红线；"
        f"对比表 6-2 可知，滚动方案较“2027 一次购齐”不仅消除了首年超预算违规（后者净采购超限 `1,394.20` 万元），还借由 2028—2029 年 `12%—20%` 技术迭代降价直接**节省三年财政支出 `379.94` 万元、节省寿命成本现值 `318.40` 万元**；当设备设计寿命缩短为 5 年时，基准滚动方案寿命现值为 `{q4_sum.at['基准滚动','五年LCC']:,.2f}` 万元，成本优势依然成立。"
    )
    doc.table_caption("表 6-1  基准滚动方案 2027—2029 年采购进度、预算执行与覆盖爬坡明细")
    doc.three_line_table(
        ["年度", "新增/在役", "站数/桩数/换电", "覆盖(单/日)", "覆盖率(%)", "净采购(万)", "新增配套", "运维+电费", "年度总支出", "人力替代上界"],
        [
            [int(yr), f"{int(r['新增台数'])} / {int(r['在役台数'])}", f"{int(r['投放站数'])} / {int(r['累计充电桩'])} / {int(r['需增配换电台数'])}",
             f"{r['覆盖单/日']:,.0f}", f"{r['覆盖率%']:.2f}", f"{r['设备净支出']:,.2f}", f"{r['新增配套']:,.1f}",
             f"{r['运维']+r['电费']:,.2f}", f"{r['年度支出']:,.2f}", f"{r['人工成本替代上界']:,.2f}"]
            for yr, r in q4_base.iterrows()
        ],
        alignments=["center", "center", "center", "right", "right", "right", "right", "right", "right", "right"],
        font_sz=17,
    )
    doc.table_caption("表 6-2  分阶段滚动采购与 2027 一次性购齐全覆盖方案对照（万元）")
    doc.three_line_table(
        ["采购模式", "逐年新增", "末期台数", "首年净采", "首年总支出", "三年总支出", "6 年 LCC", "5 年 LCC", "合规判定"],
        [[r["采购模式"], r["逐年新增"], int(r["期末台数"]), f"{r['首年净支出']:,.2f}", f"{r['首年总支出']:,.2f}",
          f"{r['三年总支出']:,.2f}", f"{r['六年LCC']:,.2f}", f"{r['五年LCC']:,.2f}", r["预算合规性"]]
         for _, r in data["q4_proc_cmp"].iterrows()],
        alignments=["left", "center", "right", "right", "right", "right", "right", "right", "center"],
        font_sz=17,
    )
    doc.add_figure(FIG_DIR / "图4_1_基准滚动年度支出与覆盖率爬坡.png", "图 4-1  基准滚动方案 2027—2029 年财政支出构成与全市覆盖率爬坡")

    doc.h2("6.3 多因素灵敏度分析与 2029 年动态分支应对")
    doc.body_p(
        "表 6-3 系统评估价格波动（`±15%`）、技术降价冻结、补贴维持 `30%`、价补全冻结、需求波动（`±20%`）、极端联合冲击（`单价+15%且任务+20%`）及锁定前两年后 `2029` 任务突变的响应："
    )
    doc.bullet_p("**单价波动的非对称冲击**：单价下浮 15% 节省财政 `722.28` 万元，而上浮 15% 则剧增 `768.84` 万元且被迫调整至低价高负载机群（末期增至 `105` 台），根源在于高价机型提前触及单台 25 万元补贴天花板，补贴实际抵扣率下降。")
    doc.bullet_p("**技术降价是决定采购节奏的第一杠杆**：一旦 2028—2029 年技术降价未能实现（“无技术降价”），后期保留成本反而因补贴退坡（`30%→15%`）显性高于早期，迫使模型将全部远期需求前移，采购路径骤变为 **`68/33/0`** 台并多支 `341.08` 万元；而仅冻结补贴维持 `30%` 可节省 `220.83` 万元。")
    doc.bullet_p("**联合高压鲁棒性与 2029 年弹性分支**：即便在**单价+15% 且任务+20%**联合承压下，模型仍可在不突破年度和 12,000 万元红线前提下达成 100% 末期覆盖（三年支出 `6,793.79` 万元）。若 2027—2028 已按 `60/28` 到货，当 2029 需求上浮 20% 时，机械照搬原 13 台清单覆盖率将跌至 **`98.55%`**，而通过当年滚动补购至 `16` 台（追加 `76.97` 万元）即可重回 `100.00%`。")
    doc.table_caption("表 6-3  11 组预知与远期动态滚动情景灵敏度对比汇总")
    doc.three_line_table(
        ["情景名称", "逐年新增", "期末台数", "末覆盖率%", "三年支出(万)", "较基准变化", "六年 LCC", "五年 LCC", "人工 PV 上界"],
        [
            [idx, r["逐年新增"], int(r["期末台数"]), f"{r['期末覆盖率%']:.2f}", f"{r['三年支出']:,.2f}",
             f"{r['较基准变化']:+.2f}", f"{r['六年LCC']:,.2f}", f"{r['五年LCC']:,.2f}", f"{r['三年人工PV上界']:,.2f}"]
            for idx, r in q4_sum.iterrows()
        ],
        alignments=["left", "center", "right", "right", "right", "right", "right", "right", "right"],
        font_sz=17,
    )
    doc.add_figure(FIG_DIR / "图4_2_多因素三年支出灵敏度龙卷风图.png", "图 4-2  预知与联合压力情景下三年财政支出相对基准的变化（万元）")

    doc.h2("6.4 面向 H 市示范工程的量化政策建议")
    doc.bullet_p("**1. 坚持分阶段滚动投运，严守财政红线与技术红利**：放弃“一步到位”（超 2027 净采限额 `1,394.2` 万），按 `60/28/13` 三批推进既零违规又可净省三年支出 `379.94` 万元、省全周期 LCC `318.40` 万元。")
    doc.bullet_p("**2. 将 2028 年技术迭代降价挂钩写入框架合同**：技术降价停滞将触发 `341.08` 万元额外开支并引发 2027—2028 集中扩建，建议采取“首年保供、次年降价调价条款+阶梯回扣”锁定 `0.88` 与 `0.80` 价格红利。")
    doc.bullet_p("**3. 为 2029 年远期批次设立 ±20% 柔性增补包**：预留远期弹性追加额度约 `80` 万元，防止末端需求上扬时覆盖率跌落 `98.55%`。")
    doc.bullet_p("**4. 针对补贴封顶效应优化高价特种采购比选池**：单价+15% 时高价机超 25 万元补贴封顶线会激增 `768.84` 万元支出，宜引入防爆特种多厂商二次竞价压降单台溢价。")
    doc.bullet_p("**5. 同步列支充电桩、长班换电与逐年扩大的运维预算**：2029 年年度运维及电费已跃升至 `344.33` 万元（较首年翻倍），财政预算需单设 `43` 桩与 `40` 台次换电包的专项运维池。")
    doc.bullet_p("**6. 建立 R4 涉化工与 R5 高危现场联合验收与并行排班制度**：严守 R4/R5 全年 100% 覆盖与防爆强制入网，并在多机协作站推行标准化组合负载分批派工流程。")
    doc.bullet_p("**7. 以实绩替岗审计闭环考核三年财政产出**：三年累计替岗人工收益 PV 上界达 `6,792.24` 万元，建议以站点实测减员或转岗成效拨付次年运营补贴，优先加速高收益服务站达标。")

    # 第七部分
    doc.h1("七、模型评价与改进方向")
    doc.body_p(
        "**模型主要优点**：（1）构建了全链条统一的数据校准与校验接口，对单机/组合负载、人工成本差异及 `R044` 极值拉伸全部透明披露；（2）提出分组等权聚类与五维重归一化 CRITIC 组合评价，从机理上消除了指标数量偏差与合成维度方差压缩失真；（3）将 MILP 精确锚点、可行性修复与 NSGA-II 前沿搜索结合，同时嵌入紧化 Big-M 的三阶段滚动 MILP，兼具全球最优精度与政策可解释性。"
    )
    doc.body_p(
        "**模型局限与改进方向**：（1）当前以日均班次折算系数 `0.92` 刻画宏观产能，未建模早晚高峰排队等待引起的作业节拍损耗，后续可接入离散事件排队仿真校准站点富余率；（2）换电增配仅识别到具体站台数并留足财政余量，尚缺分型号快充桩与电池包周转数的物理热管理标定；（3）未显式纳入同一厂商批量采购的阶梯集采折扣与质保捆绑优惠，后续可在整数规划中引入分段线性折扣函数进一步压低成本。"
    )

    # AI工具使用声明（严格在参考文献之前）
    doc.h1("AI 工具使用声明")
    doc.body_p(
        "本参赛队在大赛过程中使用了AI工具，主要用于【Python辅助编程、数据核验与公式排版润色】，详细使用情况见附录。"
    )

    # 参考文献（分页）
    doc.page_break()
    doc.h1("参考文献")
    refs = [
        "MacQueen J. Some methods for classification and analysis of multivariate observations. Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability, 1: 281-297, 1967.",
        "Rousseeuw P J. Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics, 20: 53-65, 1987.",
        "Hubert L, Arabie P. Comparing partitions. Journal of Classification, 2: 193-218, 1985.",
        "Diakoulaki D, Mavrotas G, Papayannakis L. Determining objective weights in multiple criteria problems: The CRITIC method. Computers & Operations Research, 22(7): 763-770, 1995.",
        "Deb K, Pratap A, Agarwal S, et al. A fast and elitist multiobjective genetic algorithm: NSGA-II. IEEE Transactions on Evolutionary Computation, 6(2): 182-197, 2002.",
        "Huangfu Q, Hall J A J. Parallelizing the dual revised simplex method. Mathematical Programming Computation, 10(1): 119-142, 2018.",
        "OpenAI Codex, GPT-6系列, OpenAI, 2026-11-27至2026-11-29.",
        "Antigravity, Gemini, Google, 2026-11-27至2026-11-29.",
    ]
    for number, rf in enumerate(refs, start=1):
        doc.reference_p(number, rf, after=30)

    # 附录（分页）
    doc.page_break()
    doc.h1("附录")
    doc.h2("附录 A：AI 工具使用详情")
    doc.body_p("一、所用 AI 工具名称和版本", indent=False, after=20)
    doc.three_line_table(
        ["序号", "AI 工具名称", "版本/型号", "开发机构/公司", "使用日期"],
        [
            ["1", "OpenAI Codex", "GPT-6 系列（具体版本号未公开）", "OpenAI", "2026-11-27—2026-11-29"],
            ["2", "Antigravity", "Gemini（具体版本号未公开）", "Google", "2026-11-27—2026-11-29"],
        ],
        alignments=["center", "left", "left", "left", "center"],
        font_sz=18,
    )
    doc.body_p("二、具体使用目的和环节", indent=False, after=20)
    doc.three_line_table(
        ["序号", "使用环节（论文章节）", "使用目的", "使用的 AI 工具"],
        [
            ["1", "数据清洗与口径核验（一、三章）", "编写 Excel 跨表核查、更正版字段映射与自洽断言脚本", "OpenAI Codex / Antigravity"],
            ["2", "算法实现与求解加速（四至六章）", "辅助调试重归一化 CRITIC、NSGA-II 预算修复与 HiGHS MILP 代码", "OpenAI Codex / Antigravity"],
            ["3", "图表绘制与初稿结构生成（全文）", "导出 300 dpi 统计图、构建模板化 OOXML Word 初稿框架", "OpenAI Codex / Antigravity"],
        ],
        alignments=["center", "left", "left", "left"],
        font_sz=18,
    )
    doc.body_p("三、关键交互记录", indent=False, after=20)
    doc.body_p("以下记录根据工程文件中的模型修订内容与生成脚本留痕整理，用于披露 AI 辅助的主要输入与输出范围；模型假设、参数选择、结果解释及最终提交责任均由参赛队承担。", indent=False, after=20)
    doc.body_p(
        "**交互记录 1**：提示词（Prompt）——“根据组委会更正说明（R044 额定负载由 74.7 kg 更正为 200 kg、适配阈值乘以 50），核查四表口径矛盾并统一问题一至四模型。”"
        "AI 回复（摘要）——定位出单机严格负载仅 9/36 站可行（16.78%）与组合负载 36/36 站全可行的核心分歧，补充 `2,792` vs `2,498` 万元人工成本核查，并构建共享校验模块 `attachment_schema.py`。",
        indent=False,
        after=25,
    )
    doc.body_p(
        "**交互记录 2**：提示词（Prompt）——“改进问题二客观赋权偏差及问题三、问题四求解稳定性，完成图件导出与初稿排版。”"
        "AI 回复（摘要）——诊断出原尺度 CRITIC 的合成维度方差压缩偏差并改为重归一化 CRITIC；为问题三 NSGA-II 加入 MILP 锚点与预算修复算子；紧化问题四滚动 MILP Big-M，并采用分情景独立进程复算，使 11 组情景相对间隙均不超过 `0.0100%`。",
        indent=False,
        after=25,
    )
    doc.body_p("四、采纳和人工修改情况", indent=False, after=20)
    doc.three_line_table(
        ["序号", "AI 辅助内容概述", "采用方式", "人工审查与约束"],
        [
            ["1", "四问计算脚本与数据断言模块", "部分采纳", "人工审核模型数学定义，补充 R4 化工防爆规则与单/组合负载双口径论证"],
            ["2", "重归一化 CRITIC 与 NSGA-II 修复算子", "采纳并改写", "人工校验权重与理想距离排序断言，限定 5/6 年寿命对照口径"],
            ["3", "初稿文字描述与排版模板脚本", "结构化采用", "以复算输出为唯一数值来源，删除无法由附件或模型结果支持的无条件结论"],
        ],
        alignments=["center", "left", "center", "left"],
        font_sz=18,
    )

    doc.h2("附录 B：推荐折中方案 36 站部署明细与支撑材料清单")
    rec_stations = data["q3_stations"][data["q3_stations"]["方案"] == "推荐折中型"].copy()
    doc.table_caption("附表 B-1  推荐折中型（2027）36 个站点完整部署、配桩、覆盖与换电明细")
    doc.three_line_table(
        ["站点", "场景", "风险", "需求", "型号及数量", "台", "桩", "覆盖", "缺口", "首年支出", "换电需求"],
        [
            [r["站点编号"], r["场景"][:4], r["风险"], int(r["需求"]), r["产品及数量"], int(r["台数"]),
             int(r["桩数"]), f"{r['覆盖']:.1f}", f"{r['缺口']:.1f}", f"{r['首年支出']:.2f}", r["需增配换电型号及数量"]]
            for _, r in rec_stations.iterrows()
        ],
        alignments=["center", "left", "center", "right", "center", "right", "right", "right", "right", "right", "center"],
        font_sz=16,
    )
    doc.body_p(
        "**随附支撑材料清单**：（1）共享口径校验模块 `attachment_schema.py`；（2）问题一至问题四可复现脚本 `问题一/复算.py`、`问题二/复算.py`、`问题三/复算.py`、`问题四/复算.py`；"
        "（3）全量结果数据表 `问题二/48款评分与站点.csv`、`问题三/三套方案逐站采购.csv`、`问题三/推荐方案换电清单.csv`、`问题四/年度采购与预算.csv`、`问题四/逐站滚动采购.csv`；"
        "（4）11 张 300 dpi 统计分析原图（`论文/图片/*.png`）；（5）论文一键生成脚本 `论文/生成论文初稿.py`。",
        indent=False,
        after=35,
    )

    doc.h2("附录 C：软件环境、复现命令与程序索引")
    doc.body_p(
        "**使用软件与依赖环境**：macOS（Python 3.13.9）、`numpy`、`pandas`、`scipy`（内置 HiGHS 混合整数规划求解器）、`scikit-learn`、`matplotlib`、`openpyxl`、`lxml`、`Pillow`。"
        "在仓库根目录依次执行以下四条命令即可完整复现本文全部计算与图表："
        "`python 问题一/复算.py`、`python 问题二/复算.py`、`python 问题三/复算.py`、`python 问题四/复算.py`。",
        indent=False,
        after=30,
    )
    doc.three_line_table(
        ["文件", "作用", "主要输出"],
        [
            ["attachment_schema.py", "附件字段映射、数据更正与跨表自洽断言", "统一的数据读取接口"],
            ["问题一/复算.py", "聚类、稳定性检验与场景需求分析", "问题一分析.html"],
            ["问题二/复算.py", "CRITIC 组合赋权、短名单与扰动检验", "48款评分与站点.csv"],
            ["问题三/复算.py", "多目标采购、代表方案与逐站分配", "三套方案逐站采购.csv"],
            ["问题四/复算.py", "滚动 MILP 与 11 组灵敏度情景", "年度采购与预算.csv"],
            ["论文/生成论文初稿.py", "读取复算结果并按竞赛模板生成论文", "论文 Word 文件"],
        ],
        alignments=["left", "left", "left"],
        col_widths=[2700, 3900, 2470],
        font_sz=18,
    )
    doc.body_p("按照竞赛格式规范，以下附录给出实际使用的全部计算机源程序；同一批源文件亦纳入电子支撑材料。复现时应先运行四问脚本，再运行论文生成脚本；任一数据断言失败均应停止生成并检查附件版本。", indent=False, after=30)
    code_sources = [
        ("C.1 共享口径与校验模块（attachment_schema.py）", ROOT / "attachment_schema.py"),
        ("C.2 问题一复算源码（问题一/复算.py）", ROOT / "问题一" / "复算.py"),
        ("C.3 问题二复算源码（问题二/复算.py）", ROOT / "问题二" / "复算.py"),
        ("C.4 问题三复算源码（问题三/复算.py）", ROOT / "问题三" / "复算.py"),
        ("C.5 问题四复算源码（问题四/复算.py）", ROOT / "问题四" / "复算.py"),
        ("C.6 论文生成源码（论文/生成论文初稿.py）", ROOT / "论文" / "生成论文初稿.py"),
    ]
    for sec_title, code_path in code_sources:
        doc.code_block(sec_title, code_path.read_text(encoding="utf-8"))

    doc.save(OUT_DOCX, PAPER_TITLE)
    print(f"Generated: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_paper()
