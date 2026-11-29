# 本程序及代码是在AI工具辅助下完成的。
# AI工具名称:OpenAI Codex / Antigravity,版本/型号:GPT-6系列 / Gemini,开发机构/公司:OpenAI / Google,版本发布日期:未公开（使用日期:2026-11-27—2026-11-28）
"""用法：python 复算.py [附件.xlsx]。依赖 pandas、openpyxl、numpy、scikit-learn、matplotlib。"""
import base64
import io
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


def embed(fig, alt, filename=None):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white")
    if filename:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / filename, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    data = base64.b64encode(buf.getvalue()).decode()
    return f'<img alt="{alt}" src="data:image/png;base64,{data}">'


fig, ax = plt.subplots(figsize=(8.2,4.2),layout="constrained")
for group, color, marker in zip(order, colors, ["o","s","^"]):
    g = p[p["产品群"].eq(group)]
    ax.scatter(g["单价"],g["性能分"],s=48,label=f"{group}（{len(g)} 款）",color=color,marker=marker,alpha=.83)
for pid,offset in [("R025",(6,2)),("R007",(-15,11)),("R044",(-20,-15))]:
    ax.annotate(pid, p.loc[pid,["单价","性能分"]],xytext=offset,textcoords="offset points",fontsize=9)
ax.set(xlabel="单价（万元/台）",ylabel="通用性能分（0–100）",ylim=(0,100))
ax.legend(frameon=False, loc="upper left",ncol=3,fontsize=9)
ax.grid(axis="y",alpha=.18)
price_fig = embed(fig, "48 款机器人单价与通用性能散点图", "图1_1_价格性能分层散点图.png")
fig, ax = plt.subplots(figsize=(7.6,3.8), layout="constrained")
ax.plot(validation.index, validation["轮廓系数"], marker="o", color="#176985")
ax.axvline(3, color="#b65f34", linestyle="--", linewidth=1.2, label="题意指定三类")
ax.set(xlabel="聚类数 K", ylabel="轮廓系数", xticks=validation.index)
ax.grid(axis="y", alpha=.18)
ax.legend(frameon=False)
validation_fig = embed(fig, "不同聚类数的轮廓系数", "图1_2_聚类数轮廓系数对比.png")
fig, axes = plt.subplots(1,2,figsize=(10.2,4.4),layout="constrained",sharey=True)
d = a.sort_values("任务量")
for ax,col,label,color in zip(axes,["任务量","初筛强度"],["日均任务量（单/日）","每款初筛机型对应的日均任务量"],["#176985","#b65f34"]):
    bars = ax.barh(d.index,d[col].fillna(0),color=color,height=.58)
    ax.bar_label(bars,fmt="%.0f" if col=="任务量" else "%.1f",padding=4,fontsize=9)
    ax.set(xlabel=label,xlim=(0,max(1,d[col].max(skipna=True)*1.23)))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0)
demand_fig = embed(fig, "七类场景任务总量与按初筛机型数计算的供给压力", "图1_3_七类场景任务与供给压力.png")


def table(frame):
    def fmt(value):
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return '<div class="scroll">'+frame.to_html(border=0, float_format=fmt, na_rep="—")+"</div>"


price = p["单价"]
zero = sites[sites["复核款数"].eq(0)]
strict_cols = ["初筛并集","矩阵并集","复核并集","单站最少","初筛强度","矩阵强度","缺口下界"]
top = a["初筛强度"].dropna().sort_values(ascending=False).iloc[:3]
ranking = "、".join(f"{name}（{v:.1f}）" for name,v in top.items()) or "无可计算场景"
if a["初筛并集"].eq(0).any():
    pressure_note = "<p>更正版附件按表头解释后，部分场景的初筛并集为零，此时“任务量÷可选型号数”无定义，表中以空值表示、图中以零占位。不能把此零值解释为供给压力低；应结合复核款数和缺口下界判断无法覆盖的站点。</p>"
else:
    pressure_note = (
        f"<p>在组合负载口径下，七类场景初筛并集为 {int(a['初筛并集'].min())}–{int(a['初筛并集'].max())} 款，"
        f"经附件 3 适配阈值与附件 3b 防护、防爆及 TRL 复核后，复核并集为 {int(a['复核并集'].min())}–{int(a['复核并集'].max())} 款，"
        f"供给压力前三依次为{ranking}。其中应急救援全场景复核并集仅 {int(a.at['应急救援','复核并集'])} 款、"
        f"单站最少仅 {int(a.at['应急救援','单站最少'])} 款，选型约束最紧。</p>"
    )
if len(zero):
    gap_block = (
        f"<h3>存在明确任务缺口的站点</h3>{table(zero[['场景','名称','风险','任务量','矩阵非负款数','复核款数','缺口下界','单项瓶颈']])}"
        "<p>上表逐站列出更正版要求下的候选数与单项瓶颈。某项性能门槛已使候选集为空时，增加同型号台数不能补足该指标差距。</p>"
        "<p>“单项瓶颈”指仅这一项就足以排除该站接受类别下的全部候选机型。全部站点的缺口下界合计 "
        f"{sites['缺口下界'].sum():.0f} 单/日。产品库能核验的安全字段有限，最终部署还需核实对应等级所要求的功能安全与认证材料。</p>"
    )
else:
    gap_block = (
        "<h3>站点技术可达性与任务缺口下界</h3>"
        "<p>在站点组合负载口径下，36 个站点均存在可行部署组合，单站任务缺口下界均为 0 单/日（预算约束下的实际缺口在问题三中核算）。"
        "产品库能核验的安全字段有限，最终部署还需核实对应等级所要求的功能安全与认证材料。</p>"
    )
html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>问题一｜候选产品与场景需求</title><style>
*{{box-sizing:border-box}}body{{max-width:1150px;margin:auto;padding:36px 30px 70px;font:16px/1.7 system-ui,sans-serif;color:#21343c}}
h1{{font-size:32px;line-height:1.3}}h2{{font-size:23px;margin:38px 0 8px;border-bottom:2px solid #266a79;padding-bottom:6px}}h3{{font-size:18px}}
img{{max-width:100%;height:auto}}.scroll{{overflow-x:auto;margin:14px 0 22px}}table{{border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{padding:6px 10px;border-bottom:1px solid #dce4e5;text-align:right}}thead th{{background:#eaf1f1}}tbody th{{text-align:left}}p{{max-width:91ch}}
.note{{color:#53666e;font-size:14px}}summary{{cursor:pointer;font-weight:600}}details{{margin:20px 0}}@media print{{body{{padding:0}}.scroll{{overflow:visible}}details{{break-before:page}}}}
</style><main><h1>问题一｜候选产品与场景需求</h1>
<p>48 款产品对应 36 个站点，每日共有 {sites['任务量'].sum():,} 单任务。在附件 1、2 可直接核验的条件下，每款可选型号分摊任务量最高的三个场景依次为{ranking}。另有 {len(zero)} 个站点找不到同时满足要求的产品。</p>
<h2>一、产品价格与性能</h2><p>单价从 {price.min():.1f} 到 {price.max():.1f} 万元，最高约为最低的 {price.max()/price.min():.2f} 倍。下表按产品等权统计，标准差为样本标准差，Q1 和 Q3 为第 25 和 75 百分位。</p>{table(desc)}
<h3>三类产品的价格与能力分布</h3>{price_fig}
<p>通用性能分只用于二维展示：自由度、负载、速度、续航、定位精度、泛化评分和标称产能经极差正向化后等权平均。正式聚类不再把七项能力压缩成一个分数，而是使用上述七项性能、单价与年运维、防尘与防水等级、防爆认证、质保和 TRL 共 14 个变量。各变量先标准化；再令性能、经济、环境防护、防爆、成熟度五组的平方权重和相同，避免性能组因变量多而自动主导距离。将防爆单列是因为它是 R5 场景的准入硬条件，不能被一般 IP 指标稀释。K-means 固定种子 2026，每次初始化 100 次，取组内平方和最小解。</p>
{validation_fig}{table(validation)}
<p>题面给出“旗舰型、性价比主力、特种专用”三种业务类型。虽然内部评价指标在增加类别数时仍有改善，但更细分类会削弱与题面产品定位的对应关系，并增加后续选型解释的复杂度。因此综合题面框架、分类简洁性和业务可解释性，以 K＝3 作为主模型，其轮廓系数为 {sil:.3f}；K＝2—6 的结果作为对照。Calinski–Harabasz 指数和轮廓系数通常越大越好，Davies–Bouldin 指数通常越小越好。为检验三分类是否依赖少数样本，重复 200 次无放回抽取 80% 产品并重新聚类；与主模型在同一子样本上的调整兰德指数均值为 {stability.mean():.3f}，第 5—95 百分位为 {np.quantile(stability,.05):.3f}—{np.quantile(stability,.95):.3f}。该指标已消除类别标签置换影响，越接近 1 表示分群越稳定。</p>
{table(profile)}
<p>均价单位为万元/台，均负载为 kg，均续航为 h，均产能为单/日。最后一列表示每万元购置价对应的标称日产能，按组均产能除以组均价计算。类别名称依据聚类中心事后解释：性能中心较高者为旗舰型，均价较低的一组按题意命名为性价比主力。按每万元对应的标称日产能计，旗舰型为 {profile.loc['旗舰型','标称产能/均价']:.2f}，性价比主力为 {profile.loc['性价比主力','标称产能/均价']:.2f}。防爆特征集中者为特种专用。命名不参与聚类计算。</p>
<details><summary>展开 48 款产品的分群明细</summary>{table(p[['型号','机型','产品群','单价','年运维','性能分','防护','防爆','TRL','标称产能']])}</details>
<h2>二、站点需求结构</h2><p>任务量单位为单/日，人力为可替代人数，人工成本为现有年成本（万元/年）。R1–R5 列为各级站点数，R5 风险最高。人工成本和可替代人力均为现状数据，实际节省额取决于后续部署。</p>
{table(a[['站数','任务量','占比%','人力','人工成本','R1','R2','R3','R4','R5']].pipe(lambda t: pd.concat([t,t.sum().to_frame('合计').T])))}
<p>酒店商超服务承担 {a.at['酒店商超服务','占比%']:.2f}% 的任务量。工业巡检占 {a.at['工业巡检','占比%']:.2f}%，可替代人力为 {a.at['工业巡检','人力']:.0f} 人，现有人工成本为 {a.at['工业巡检','人工成本']:.0f} 万元/年。应急救援共 {a.at['应急救援','任务量']:.0f} 单/日，其中 R4/R5 站点 {a.loc['应急救援',['R4','R5']].sum():.0f} 个；选型不能只按任务量排序。</p>
<h2>三、需求压力与站点缺口</h2>{demand_fig}
<p><b>附件 1、2 初筛。</b>按站点可接受机型筛选，再核对自由度、续航、泛化评分和最高定位误差。最低负载解释为站点部署组合的总额定负载要求；若在单站采购上限内，即使全部采用当前技术候选中的最高负载型号仍无法达到门槛，则判定本站不可部署。对同一场景各站的技术候选编号取并集、去重，具体采购数量在问题三中确定。</p>
<p><b>用附件 3、4 复核。</b>“矩阵并集”只要求适配分非负，与附件概览的缺口提示口径一致；“复核并集”要求通过初筛且达到本站适配分阈值。“单站最少”为场景内各站复核款数的最小值。矩阵的 −1 只作不可行标记。</p>{table(a[strict_cols].sort_values('初筛强度',ascending=False))}
{pressure_note}
<p><b>任务缺口下界（单/日）。</b>对每个站取通过复核产品的最高标称日产能，乘以 {factor} 和本站台数上限，得到该站产能上界。无合格机型时上界为零。逐站计算 max(0, 任务量 − 产能上界)，再按场景求和，各站的富余产能不跨站抵扣。该估算允许同一型号多台采购，暂不加预算和排班限制；标称值按双班口径使用，24 小时站点不重复翻倍，其他站点也先取此乐观上界。缺口为零仅表示此项上界检查通过。</p>
{gap_block}
<details><summary>展开 36 个站点的需求、候选数量及型号</summary>{table(sites)}</details>
<h2>数据口径与复算</h2><p>来源为赛题最新版附件 Excel，附件 2 按更正版字段名读取。依出题方说明，附件 1 中唯一的 74.7 kg 额定负载记录按 200 kg 计算，附件 2 的适配分阈值乘以 50 后与附件 3 的 0—100 分比较。最低智能泛化分及单站采购上限直接采用表中原值。考虑站点任务可由多台机器人协同或分批完成，最低负载按同站采购组合的总额定负载约束处理，即 ΣⱼLⱼxᵢⱼ≥Lᵢmin；单台仍须满足其他不可分解硬门槛。需要如实披露两处数据特征：① 按更正版表头读取的现有人工成本合计为 {sites['人工成本'].sum():,.0f} 万元/年（与 00-说明中的 2,498 万元/年存在 {sites['人工成本'].sum()-2498:,.0f} 万元口径差异，本文统一按更正版字段值核算）；② R044 额定负载由 74.7 kg 更正为 200 kg 后成为极端离群值，会在线性极差归一化中压缩其余 47 款的负载分。</p>
{table(load_compare)}
<p>若将最低负载解释为每台机器人必须独立达到的门槛，仅 {int(single_ok.sum())} 站存在候选，可行站点任务量 {single_demand:,.0f} 单/日，占全市 {100*single_demand/s['任务量'].sum():.2f}%。该保守口径作为敏感性与局限性结果；主模型采用组合负载口径，但仅适用于任务可拆分、可并行或可分批完成的场景。</p>
<details><summary>展开单机严格负载口径下受阻的 {len(single_blocked)} 个站点明细</summary>{table(single_blocked)}</details>
<p class="note">这些表与图是基于竞赛模拟数据的辅助复算材料。分析由 OpenAI Codex（GPT-6 系列）与 Antigravity（Gemini）辅助生成（2026-11-27 至 2026-11-28）；具体模型版本发布日期未提供。随附脚本包含数据列映射、聚类输入、筛选条件和作图步骤。</p></main></html>"""
(OUT/"问题一分析.html").write_text(html,encoding="utf-8")
print(profile.to_string(), a.to_string(), load_compare.to_string(), sep="\n")
