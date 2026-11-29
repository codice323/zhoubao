# 本程序及代码是在AI工具辅助下完成的。
# AI工具名称:OpenAI Codex / Antigravity,版本/型号:Codex / Gemini（云端版本未公开）,开发机构/公司:OpenAI / Google,版本发布日期:未公开（使用日期:2026-11-27—2026-11-29）
# 说明：数学模型、约束定义与参数口径由参赛队独立设计与核验，AI 工具仅用于代码调试、断言检查与绘图辅助。
"""python 复算.py [附件.xlsx]；依赖 pandas、numpy、openpyxl、matplotlib。结果写入脚本所在目录与论文图件目录。"""
from itertools import product
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from attachment_schema import (apply_product_corrections, default_book,
                               read_sites, site_technical_eligibility,
                               validate_workbook)

out = Path(__file__).resolve().parent
book = Path(sys.argv[1]) if len(sys.argv) > 1 else default_book(out.parent)
p = pd.read_excel(book, sheet_name="01-附件1产品库", header=1).set_index("产品编号").sort_index()
p.columns = ["型号","机型","厂商","自由度","负载","速度","续航","误差","感知","泛化","IP","防爆",
             "单价","年运维","质保","TRL","产能"]
p = apply_product_corrections(p)
s = read_sites(book)
matrix = pd.read_excel(book, sheet_name="03-附件3适配矩阵", header=1).set_index("站点编号")
rules = pd.read_excel(book, sheet_name="04-附件3b危险约束", header=1).set_index("危险等级")
cfg = pd.read_excel(book, sheet_name="05-附件4政策参数", header=1).set_index("参数名称")
validate_workbook(p, s, matrix, rules, cfg)
matrix = matrix.loc[s.index, p.index]

# 防尘、防水两位分别比较；附件仅列明 R5 全部强制防爆，R4 的条件性要求待逐站核验。
hardware = pd.DataFrame(index=rules.index, columns=p.index, dtype=bool)
for risk, rule in rules.iterrows():
    need = rule["最低防护等级"]
    ip_pass = (p["IP"].str[2].astype(int) >= int(need[2])) & (p["IP"].str[3].astype(int) >= int(need[3]))
    hardware.loc[risk] = ip_pass & (p["防爆"].eq("是") if rule["是否强制防爆认证"].startswith("是") else True)

eligible = site_technical_eligibility(p, s, matrix, rules, ip_col="IP", err_col="误差", include_r4_chem=True)


def scaling(series, cost=False):
    span = series.max()-series.min()
    if span == 0:
        raise ValueError(f"指标 {series.name} 在样本中无差异，请复核指标设置")
    return 100*((series.max()-series) if cost else (series-series.min()))/span


def critic_weights_for(frame):
    std = frame.std(ddof=0).to_numpy()
    corr = frame.corr().to_numpy()
    info = std * (1 - corr).sum(axis=1)
    if not np.isfinite(info).all() or info.sum() <= 0:
        raise ValueError("CRITIC 权重无法计算，请检查维度方差和相关矩阵")
    return info / info.sum()


perf = ["自由度","负载","速度","续航","误差","泛化"]
axes = pd.DataFrame(index=p.index)
axes["性能"] = pd.concat([scaling(p[c],cost=c=="误差") for c in perf],axis=1).mean(axis=1)
axes["经济"] = .4*scaling(p["单价"],True)+.4*scaling(p["年运维"],True)+.2*scaling(p["质保"])
axes["适配"] = eligible.groupby(s["场景"]).mean().mean(axis=0)*100
axes["安全"] = hardware.mean()*100
axes["成熟度"] = scaling(p["TRL"])
assert axes.notna().all().all() and axes.ge(0).all().all() and axes.le(100+1e-10).all().all()
# 政策权重表达示范项目的价值取向；CRITIC 先对五个一级维度做极差重归一化到 [0,100]，
# 消除合成维度（如 6 项性能均值）与单变量（TRL）之间的尺度方差压缩偏差。
policy_weights = np.array([.30,.20,.25,.15,.10])
raw_critic_weights = critic_weights_for(axes)
axes_norm = axes.apply(scaling)
critic_weights = critic_weights_for(axes_norm)
weights = .5*policy_weights + .5*critic_weights
weights = weights/weights.sum()
unit = axes.to_numpy()
base_scores = unit @ weights
names = p.index.to_numpy()


def order(scores):
    # 针对未显示的精度排序，数值误差范围内同分以产品编号升序。
    return np.argsort(-np.round(scores,12),axis=-1,kind="stable")


base_order = order(base_scores)
base_rank = np.argsort(base_order)+1
base_set = set(names[base_order[:15]])


def test_factors(factors):
    w = np.atleast_2d(factors)*weights
    w = w/w.sum(axis=1, keepdims=True)
    ranking = order(w @ unit.T)
    return ranking, np.argsort(ranking,axis=1)+1


random = np.random.default_rng(20261127)
draws = random.uniform(.8,1.2,size=(10000,len(weights)))
_, ranks = test_factors(draws)
retained = (ranks[:,base_order[:15]] <= 15).sum(axis=1)
corner_factors = np.array(list(product([.8,1.2],repeat=5)))
corners, _ = test_factors(corner_factors)
single = []
for i, axis in enumerate(axes.columns):
    for factor in [.8,1.2]:
        f = np.ones(len(weights))
        f[i] = factor
        indices, positions = test_factors(f)
        shortlist = set(names[indices[0,:15]])
        single.append([axis, "−20%" if factor<1 else "+20%", names[indices[0,0]],
                       len(base_set & shortlist),"、".join(sorted(shortlist-base_set)) or "—",
                       "、".join(sorted(base_set-shortlist)) or "—",np.abs(positions[0]-base_rank).max()])
single = pd.DataFrame(single,columns=["维度","相对扰动","第一名","保留款数","进入前15","退出前15","全体最大名次变化"])
result = p[["型号","机型"]].join(axes)
result["总分"] = base_scores
result["名次"] = base_rank
result["通过站数"] = eligible.sum()
result["通过场景数"] = eligible.groupby(s["场景"]).any().sum()
result["入围频率%"] = (ranks<=15).mean(axis=0)*100
result["最好名次"] = ranks.min(axis=0)
result["最差名次"] = ranks.max(axis=0)
result["通过站点"] = ["、".join(s.index[eligible[k]]) or "—" for k in p.index]
result = result.sort_values("名次")
short = result.head(15)
report_cols = ["名次","型号","机型","总分","通过站数","入围频率%","最好名次","最差名次"]
result.to_csv(out/"48款评分与站点.csv",encoding="utf-8-sig",float_format="%.8f")


all_pass = eligible.any(axis=1)
short_pass = eligible[short.index].any(axis=1)
coverage = pd.DataFrame({"站点数":s.groupby("场景",sort=False).size(),
                         "全库可选站数":all_pass.groupby(s["场景"]).sum(),
                         "前15可选站数":short_pass.groupby(s["场景"]).sum(),
                         "前15可选型号数":eligible[short.index].groupby(s["场景"]).any().sum(axis=1)})
assert len(result)==48 and len(short)==15 and result.index.is_unique and len(corners)==32
assert np.all((ranks<=15).sum(axis=1)==15) and np.isclose(result["入围频率%"].sum(),1500)
corner_keep = [len(set(names[ix[:15]]) & base_set) for ix in corners]
changes = []
for factors, ix in zip(corner_factors,corners):
    selected = set(names[ix[:15]])
    if selected != base_set:
        changes.append([*["上调" if f>1 else "下调" for f in factors],
                        "、".join(sorted(selected-base_set)) or "无",
                        "、".join(sorted(base_set-selected)) or "无"])
changed_corners = pd.DataFrame(changes,columns=[*axes.columns,"进入","退出"])
winner_ids, winner_counts = np.unique(names[np.argmin(ranks,axis=1)],return_counts=True)
winners = "、".join(f"{k}（{c/len(ranks):.2%}）" for k,c in sorted(zip(winner_ids,winner_counts),key=lambda kv:-kv[1]))
weight_compare = pd.DataFrame({
    "方案": ["政策偏好权重", "原尺度CRITIC（对照）", "重归一化CRITIC权重", "等比例组合权重（主模型）"],
    "性能%": [policy_weights[0]*100, raw_critic_weights[0]*100, critic_weights[0]*100, weights[0]*100],
    "经济%": [policy_weights[1]*100, raw_critic_weights[1]*100, critic_weights[1]*100, weights[1]*100],
    "适配%": [policy_weights[2]*100, raw_critic_weights[2]*100, critic_weights[2]*100, weights[2]*100],
    "安全%": [policy_weights[3]*100, raw_critic_weights[3]*100, critic_weights[3]*100, weights[3]*100],
    "成熟度%": [policy_weights[4]*100, raw_critic_weights[4]*100, critic_weights[4]*100, weights[4]*100],
}).set_index("方案")

for font in ["Hiragino Sans GB","PingFang SC","Microsoft YaHei","Noto Sans CJK SC","SimHei"]:
    if font in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = font
        break
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,"font.size":11})


FIG_DIR = out.parent / "论文" / "图片"


def save_fig(fig, filename):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / filename, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 图 1：前 15 名五维加权得分堆叠条形图
dim_colors = ["#176985", "#428267", "#d08c3a", "#6e5a9e", "#b65f34"]
fig, ax = plt.subplots(figsize=(9.2, 5.4), layout="constrained")
ylabels = [f"#{int(short.at[idx,'名次'])} {idx} ({short.at[idx,'机型']})" for idx in short.index]
left = np.zeros(len(short))
for col, wi, color in zip(axes.columns, weights, dim_colors):
    contrib = short[col].to_numpy() * wi
    ax.barh(ylabels, contrib, left=left, height=0.66, color=color, label=f"{col} ({wi*100:.1f}%)")
    left += contrib
for y_i, tot in enumerate(short["总分"]):
    ax.text(tot + 0.7, y_i, f"{tot:.2f}", va="center", fontsize=9)
ax.invert_yaxis()
ax.set(xlabel="加权综合得分（满分 100）", xlim=(0, short["总分"].max() + 9))
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=5, fontsize=9)
ax.grid(axis="x", alpha=0.18)
save_fig(fig, "图2_1_前15名五维加权得分构成.png")

# 图 2：10,000 次联合扰动名次区间哑铃图
fig, ax = plt.subplots(figsize=(8.8, 5.2), layout="constrained")
y_pos = np.arange(len(short))
bests = short["最好名次"].to_numpy()
worsts = short["最差名次"].to_numpy()
bases = short["名次"].to_numpy()
ax.hlines(y_pos, bests, worsts, color="#8aa8b0", linewidth=2.6, zorder=1, label="最好—最差名次区间")
ax.scatter(bests, y_pos, color="#428267", s=45, zorder=2, label="最好名次")
ax.scatter(worsts, y_pos, color="#b65f34", s=45, zorder=2, label="最差名次")
ax.scatter(bases, y_pos, color="#176985", marker="D", s=46, zorder=3, label="基准名次")
ax.axvline(15.5, color="#b65f34", linestyle="--", linewidth=1.1, alpha=0.75, label="前 15 入围分界")
ax.set_yticks(y_pos)
ax.set_yticklabels([f"{idx} ({short.at[idx,'型号']})" for idx in short.index])
ax.invert_yaxis()
max_rk = int(max(16, worsts.max() + 1))
ax.set(xlabel="综合名次（10,000 次 U(0.8,1.2) 权重扰动）", xticks=range(1, max_rk + 1), xlim=(0.4, max_rk + 0.4))
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=5, fontsize=8.8)
ax.grid(axis="x", alpha=0.18)
save_fig(fig, "图2_2_前15名权重扰动名次区间.png")

print("组合权重%:", np.round(weights*100, 2))
print(weight_compare.to_string(), short[report_cols].to_string(), changed_corners.to_string(index=False), coverage.to_string(), sep="\n\n")
print("首位频率",winners,"平均保留",retained.mean(),"样本范围",retained.min(),retained.max(),"端点范围",min(corner_keep),max(corner_keep))
