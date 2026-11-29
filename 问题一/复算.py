# 本程序及代码是在AI工具辅助下完成的。
# AI工具名称:OpenAI Codex / Antigravity,版本/型号:Codex / Gemini（云端版本未公开）,开发机构/公司:OpenAI / Google,版本发布日期:未公开（使用日期:2026-11-27—2026-11-29）
# 说明：数学模型、约束定义与参数口径由参赛队独立设计与核验，AI 工具仅用于代码调试、断言检查与绘图辅助。
"""用法：python 复算.py [附件.xlsx]。依赖 pandas、openpyxl、numpy、scikit-learn、matplotlib。"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from attachment_schema import (apply_product_corrections, default_book,
                               read_sites, site_technical_eligibility,
                               validate_workbook)

OUT = Path(__file__).resolve().parent
book = Path(sys.argv[1]) if len(sys.argv) > 1 else default_book(OUT.parent)


def read(sheet, columns, index):
    frame = pd.read_excel(book, sheet_name=sheet, header=1)
    frame.columns = columns
    frame = frame.set_index(index)
    if not frame.index.is_unique:
        raise ValueError(f"工作表 {sheet} 的索引 {index} 存在重复值")
    return frame


p = read("01-附件1产品库", ["编号", "型号", "机型", "厂商", "自由度", "负载", "速度", "续航",
         "定位误差", "感知配置", "泛化", "防护", "防爆", "单价", "年运维", "质保", "TRL", "标称产能"], "编号")
p = apply_product_corrections(p)
s = read_sites(book)
m = pd.read_excel(book, sheet_name="03-附件3适配矩阵", header=1).set_index("站点编号")
policy = pd.read_excel(book, sheet_name="05-附件4政策参数", header=1).set_index("参数名称")
rules = pd.read_excel(book, sheet_name="04-附件3b危险约束", header=1, index_col=0)
validate_workbook(p, s, m, rules, policy)
scores = m.loc[s.index, p.index]
factor = float(policy.at["单台日均产能折算系数", "取值"])
elig_df = site_technical_eligibility(p, s, m, rules, ip_col="防护", err_col="定位误差", include_r4_chem=True)

units = {"自由度":"DOF", "负载":"kg", "速度":"m/s", "续航":"h", "定位误差":"mm", "泛化":"分",
         "标称产能":"单/日", "单价":"万元", "年运维":"万元/年", "质保":"年", "TRL":"级"}
desc = p[list(units)].describe().T.rename(columns={"mean":"均值","std":"标准差","min":"最小",
            "25%":"Q1","50%":"中位数","75%":"Q3","max":"最大"}).drop(columns="count")
desc.insert(0, "单位", pd.Series(units))
perf_cols = ["自由度", "负载", "速度", "续航", "定位误差", "泛化", "标称产能"]
v = p[perf_cols].copy()
v["定位误差"] *= -1
p["性能分"] = ((v-v.min())/(v.max()-v.min())).mean(axis=1)*100
# 聚类保留原始能力差异，并对性能、经济、环境防护、防爆、成熟度五组等权。
# 每组内部变量先标准化，再除以该组变量数的平方根，避免变量较多的组天然占优。
ip = p["防护"].str.extract(r"IP(\d)(\d)").astype(float)
ip.columns = ["防尘", "防水"]
cluster_raw = pd.concat([
    v,
    p[["单价", "年运维"]],
    ip.set_axis(p.index),
    p["防爆"].eq("是").astype(int).rename("防爆"),
    p[["质保", "TRL"]],
], axis=1)
feature_groups = {
    "性能": perf_cols,
    "经济": ["单价", "年运维"],
    "环境防护": ["防尘", "防水"],
    "防爆": ["防爆"],
    "成熟": ["质保", "TRL"],
}
scaled_parts = []
for cols in feature_groups.values():
    scaled_parts.append(StandardScaler().fit_transform(cluster_raw[cols]) / np.sqrt(len(cols)))
x = np.column_stack(scaled_parts)
base_model = KMeans(n_clusters=3, n_init=100, random_state=2026).fit(x)
groups = base_model.labels_
profiles = pd.DataFrame({"单价":p["单价"], "性能分":p["性能分"],
                         "防爆":p["防爆"].eq("是").astype(int)}, index=p.index).groupby(groups).mean()
special = profiles["防爆"].idxmax()
flagship = profiles.drop(special)["性能分"].idxmax()
order = ["旗舰型","性价比主力","特种专用"]
p["产品群"] = [order[2] if g == special else order[0] if g == flagship else order[1] for g in groups]
sil = silhouette_score(x, groups)

# 用多个内部指标选择 K，并用重复子样本聚类检验三分类是否依赖少数产品。
validation_rows = []
for k in range(2, 7):
    labels = KMeans(n_clusters=k, n_init=100, random_state=2026).fit_predict(x)
    validation_rows.append([k, silhouette_score(x, labels),
                            calinski_harabasz_score(x, labels), davies_bouldin_score(x, labels)])
validation = pd.DataFrame(validation_rows, columns=["聚类数K", "轮廓系数", "CH指数", "DB指数"]).set_index("聚类数K")
rng = np.random.default_rng(20261127)
stability = []
for _ in range(200):
    sample = np.sort(rng.choice(len(p), size=round(.8*len(p)), replace=False))
    sub_labels = KMeans(n_clusters=3, n_init=20,
                        random_state=int(rng.integers(0, 2**31-1))).fit_predict(x[sample])
    stability.append(adjusted_rand_score(groups[sample], sub_labels))
stability = np.asarray(stability)
profile = p.groupby("产品群").agg(款数=("型号","size"), 均价=("单价","mean"), 均性能分=("性能分","mean"),
        均负载=("负载","mean"), 均续航=("续航","mean"), 均泛化=("泛化","mean"), 均产能=("标称产能","mean"),
        防爆款数=("防爆",lambda a: a.eq("是").sum())).loc[order]
profile["标称产能/均价"] = profile["均产能"]/profile["均价"]

rows = []
base_sets, matrix_sets, strict_sets = {}, {}, {}
for sid, r in s.iterrows():
    limits = {"自由度":p["自由度"] >= r["最低自由度"],
              "续航":p["续航"] >= r["最低续航"], "定位误差":p["定位误差"] <= r["最大误差"],
              "泛化":p["泛化"] >= r["最低泛化"]}
    accepted = p["机型"].isin(r["接受机型"].split(";"))
    base = p.index[accepted & pd.DataFrame(limits).all(axis=1)]
    score = scores.loc[sid]
    strict = p.index[elig_df.loc[sid]]
    # 最低负载按站点部署组合的总额定负载解释；若采购上限内连最高负载型号也无法满足，则本站不可部署。
    load_feasible = len(strict) and r["台数上限"] * p.loc[strict,"负载"].max() >= r["最低负载"]
    if not load_feasible:
        strict = strict[:0]
    base_sets[sid], matrix_sets[sid], strict_sets[sid] = set(base), set(score[score>=0].index), set(strict)
    cap = r["台数上限"] * factor * p.loc[strict,"标称产能"].max() if len(strict) else 0
    reasons = []
    if not len(strict):
        # 单独哪条门槛就能排除全部可接受机型；组合性瓶颈另行标明。
        for name, mask in limits.items():
            if not (accepted & mask).any():
                reasons.append(name)
    rows.append([sid,r["场景"],r["名称"],r["风险"],r["时段"],r["任务量"],r["人力"],r["人工成本"],r["台数上限"],
                 len(base),len(matrix_sets[sid]),len(strict),cap,max(0,r["任务量"]-cap),
                 "、".join(reasons) or ("组合门槛" if not len(strict) else "—"),"、".join(strict) or "—"])
sites = pd.DataFrame(rows,columns=["站点","场景","名称","风险","时段","任务量","人力","人工成本","台数上限",
              "性能初筛款数","矩阵非负款数","复核款数","有效产能上界","缺口下界","单项瓶颈","复核通过编号"]).set_index("站点")

# 单机严格负载口径只用于矛盾诊断；主模型采用站点组合负载口径。
single_counts = {sid: int((elig_df.loc[sid] & (p["负载"] >= r["最低负载"])).sum()) for sid, r in s.iterrows()}
single_ok = pd.Series(single_counts).gt(0)
single_demand = s.loc[single_ok, "任务量"].sum()
single_blocked = sites.loc[~single_ok, ["场景", "名称", "风险", "任务量", "台数上限"]].copy()
single_blocked["最低负载(kg)"] = s.loc[~single_ok, "最低负载"]
single_blocked["可接受机型最高负载(kg)"] = [
    p.loc[p["机型"].isin(s.at[sid, "接受机型"].split(";")), "负载"].max()
    for sid in s.index[~single_ok]
]
load_compare=pd.DataFrame([
    ["单机严格负载",int(single_ok.sum()),int((~single_ok).sum()),single_demand,100*single_demand/s["任务量"].sum()],
    ["站点组合负载",int(sites["复核款数"].gt(0).sum()),int(sites["复核款数"].eq(0).sum()),s.loc[sites["复核款数"].gt(0),"任务量"].sum(),100*s.loc[sites["复核款数"].gt(0),"任务量"].sum()/s["任务量"].sum()]
],columns=["负载口径","可形成部署站点","无可行站点","可行站点任务量","仅按站点可行性计算的覆盖上限%"] ).set_index("负载口径")
records = []
for scene, g in sites.groupby("场景", sort=False):
    union = lambda sets: len(set().union(*(sets[i] for i in g.index)))
    demand = g["任务量"].sum()
    records.append([scene,len(g),demand,demand/sites["任务量"].sum()*100,g["人力"].sum(),g["人工成本"].sum(),
                    *[g["风险"].eq(f"R{i}").sum() for i in range(1,6)],
                    union(base_sets),union(matrix_sets),union(strict_sets),g["复核款数"].min(),
                    demand/union(base_sets) if union(base_sets) else np.nan,
                    demand/union(matrix_sets) if union(matrix_sets) else np.nan,g["缺口下界"].sum()])
a = pd.DataFrame(records, columns=["场景","站数","任务量","占比%","人力","人工成本","R1","R2","R3","R4","R5",
           "初筛并集","矩阵并集","复核并集","单站最少","初筛强度","矩阵强度","缺口下界"]).set_index("场景")

for font in ["Hiragino Sans GB","PingFang SC","Microsoft YaHei","Noto Sans CJK SC","SimHei"]:
    if font in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = font
        break
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,"font.size":11})
colors = ["#176985","#428267","#b65f34"]


FIG_DIR = OUT.parent / "论文" / "图片"


def save_fig(fig, filename):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / filename, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


fig, ax = plt.subplots(figsize=(8.2,4.2),layout="constrained")
for group, color, marker in zip(order, colors, ["o","s","^"]):
    g = p[p["产品群"].eq(group)]
    ax.scatter(g["单价"],g["性能分"],s=48,label=f"{group}（{len(g)} 款）",color=color,marker=marker,alpha=.83)
for pid,offset in [("R025",(6,2)),("R007",(-15,11)),("R044",(-20,-15))]:
    ax.annotate(pid, p.loc[pid,["单价","性能分"]],xytext=offset,textcoords="offset points",fontsize=9)
ax.set(xlabel="单价（万元/台）",ylabel="通用性能分（0–100）",ylim=(0,100))
ax.legend(frameon=False, loc="upper left",ncol=3,fontsize=9)
ax.grid(axis="y",alpha=.18)
save_fig(fig, "图1_1_价格性能分层散点图.png")

fig, ax = plt.subplots(figsize=(7.6,3.8), layout="constrained")
ax.plot(validation.index, validation["轮廓系数"], marker="o", color="#176985")
ax.axvline(3, color="#b65f34", linestyle="--", linewidth=1.2, label="题意指定三类")
ax.set(xlabel="聚类数 K", ylabel="轮廓系数", xticks=validation.index)
ax.grid(axis="y", alpha=.18)
ax.legend(frameon=False)
save_fig(fig, "图1_2_聚类数轮廓系数对比.png")

fig, axes = plt.subplots(1,2,figsize=(10.2,4.4),layout="constrained",sharey=True)
d = a.sort_values("任务量")
for ax,col,label,color in zip(axes,["任务量","初筛强度"],["日均任务量（单/日）","每款初筛机型对应的日均任务量"],["#176985","#b65f34"]):
    bars = ax.barh(d.index,d[col].fillna(0),color=color,height=.58)
    ax.bar_label(bars,fmt="%.0f" if col=="任务量" else "%.1f",padding=4,fontsize=9)
    ax.set(xlabel=label,xlim=(0,max(1,d[col].max(skipna=True)*1.23)))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0)
save_fig(fig, "图1_3_七类场景任务与供给压力.png")

print(desc.to_string(), validation.to_string(), profile.to_string(), a.to_string(), load_compare.to_string(), sep="\n\n")
print(f"\nK=3 轮廓系数={sil:.3f}，200次80%抽样 ARI 均值={stability.mean():.3f}，人工成本合计={sites['人工成本'].sum():,.0f}万元，单机可行站={int(single_ok.sum())}/36({100*single_demand/s['任务量'].sum():.2f}%)")
