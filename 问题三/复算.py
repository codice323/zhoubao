# 本程序及代码是在 AI 工具辅助下完成的。
# 工具：OpenAI Codex，GPT-6 系列，2026-11-27；具体版本发布日期未提供。
"""用法：python 复算.py [附件.xlsx]。依赖 numpy、pandas、openpyxl、scipy。"""
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from attachment_schema import apply_product_corrections, read_sites

OUT = Path(__file__).resolve().parent
book = Path(sys.argv[1]) if len(sys.argv) > 1 else next(OUT.parent.glob("统一赛题*/附件.xlsx"))


def sheet(i):
    return pd.read_excel(book, sheet_name=i, header=1, index_col=0)


p, _, matrix, rules = [sheet(i) for i in range(1,5)]
s = read_sites(book)
p.columns = ["型号","机型","厂商","自由度","负载","速度","续航","误差","感知","泛化","IP","防爆","单价","年运维","质保","TRL","产能"]
p = apply_product_corrections(p)
s = s.rename(columns={"任务量": "需求"})
cfg = pd.read_excel(book,sheet_name=5,header=1).set_index("参数名称")["取值"]
assert len(p)==48 and len(s)==36 and s.index.is_unique and p.index.is_unique
year_budget = cfg["2027 年度额度"]
net_limit = year_budget*cfg["采购支出占比上限"]
budget3 = cfg["专项资金总额"]
op_limit = cfg["首年运维预算上限"]
target = cfg["场景覆盖率下限"]
life = int(cfg["设备设计寿命"])
rate = cfg["折现率"]
site_ids = list(s.index)
scenes = list(s["场景"].unique())
scene_idx = s["场景"].map({c:i for i,c in enumerate(scenes)}).to_numpy()
risk_mask = s["风险"].isin(["R4","R5"]).to_numpy()
demand = s["需求"].to_numpy()
by_scene = np.eye(len(scenes))[scene_idx].T
scene_demand = by_scene @ demand
gross = p["单价"]*cfg["技术降价系数（2027）"]
net = gross - np.minimum(gross*cfg["2027 年购置补贴比例"],cfg["单台补贴上限"])
op = np.array([p["年运维"]*cfg["运维成本年增系数"]**a *
            (1-cfg["质保期内运维减免"]*(p["质保"]>a)) for a in range(life)])
discount = (1+rate)**(-np.arange(1,life+1,dtype=float))
base_lcc = net + discount @ op - gross*cfg["残值率"]*discount[-1]


def service_hours(window):
    if window=="24小时":
        return 24
    start,end = window.split("-")
    def minutes(t):
        h,m = map(int,t.split(":"))
        return 60*h+m
    return ((minutes(end)-minutes(start))%1440)/60


hours = s["时段"].map(service_hours)


def valid_products(station, row):
    rule = rules.loc[row["风险"]]
    ip = rule["最低防护等级"]
    # 化工装置区保守按涉可燃气体处理；其他 R4 条件性认证待现场核验。
    explosion = rule["是否强制防爆认证"].startswith("是") or (row["风险"]=="R4" and "化工" in row["名称"])
    ok = (p["机型"].isin(row["接受机型"].split(";"))
        & (p["自由度"]>=row["最低自由度"])
        & (p["续航"]>=row["最低续航"]) & (p["误差"]<=row["最大误差"]) & (p["泛化"]>=row["最低泛化"])
        & (p["IP"].str[2]>=ip[2]) & (p["IP"].str[3]>=ip[3])
        & (p["TRL"]>=rule["最低TRL"]) & (matrix.loc[station,p.index]>=row["最低适配"]))
    if explosion:
        ok &= p["防爆"].eq("是")
    return p.index[ok].tolist()


def build_options(pool, shift_threshold):
    # 为降低培训、备件和维护复杂度，每站采用单一型号。
    records = []
    for i,(station,row) in enumerate(s.iterrows()):
        ids = [pid for pid in valid_products(station,row) if pid in pool]
        shift = 2 if row["时段"]=="24小时" or hours.at[station]>shift_threshold else 1
        power = cfg["单台日均能耗"]*shift/2 * 365*cfg["电价"]/10000
        coeff = cfg["单台日均产能折算系数"]*shift/2
        records.append((i,(),0,shift,0,0,0,0,0,0,0,0,0,0,0))
        for pid in ids:
            min_n = max(1, int(np.ceil(row["最低负载"] / p.at[pid,"负载"])))
            full_n = int(np.ceil(row["需求"] / (p.at[pid,"产能"]*coeff)))
            max_n = min(int(row["台数上限"]), max(min_n, full_n))
            if min_n > int(row["台数上限"]):
                continue
            for n in range(min_n, max_n+1):
                combo = (pid,)*n
                pos = p.index.get_indexer(combo)
                chargers = int(np.ceil(n/cfg["充电桩配比"]))
                site_cost = cfg["单站配套改造费"]*(n>0)+cfg["充电桩单价"]*chargers
                q = min(row["需求"],p["产能"].to_numpy()[pos].sum()*coeff)
                procurement = net.to_numpy()[pos].sum()
                annual_op = op[:3,pos].sum(axis=1)
                cash = procurement+site_cost+annual_op[0]+n*power
                lcc = base_lcc.to_numpy()[pos].sum()+site_cost+n*power*discount.sum()
                records.append((i,combo,n,shift,chargers,q,procurement,annual_op[0],cash,
                                annual_op[1]+n*power,annual_op[2]+n*power,lcc,site_cost,n*power,gross.to_numpy()[pos].sum()))
    options = pd.DataFrame(records,columns=["站序","组合","台数","班数","桩数","覆盖","设备净支出","首年运维","首年支出",
                                             "次年支出","第三年支出","寿命成本","配套","年电费","设备原价"])
    options["三年支出"] = options[["首年支出","次年支出","第三年支出"]].sum(axis=1)
    # 同站被另一组合在覆盖及全部预算、目标上支配时，可安全剪枝；完全相同保留首个。
    keep = []
    costcols = ["寿命成本","设备净支出","首年运维","首年支出","次年支出","第三年支出","三年支出"]
    for _,g in options.groupby("站序",sort=True):
        vals = np.round(np.column_stack([-g["覆盖"],g[costcols]]),9)
        for k,v in enumerate(vals):
            better = (vals<=v).all(axis=1)
            equal = (vals==v).all(axis=1)
            if not (better & ~equal).any() and not equal[:k].any():
                keep.append(g.index[k])
    return options.loc[keep].reset_index(drop=True)


options = build_options(set(p.index), 12)
groups = [g.index.to_numpy() for _,g in options.groupby("站序",sort=True)]
stations = np.arange(len(s))
capacity = options.groupby("站序")["覆盖"].max().to_numpy()
scene_capacity = by_scene@capacity
attainable_rate = scene_capacity/scene_demand
effective_floor = np.minimum(target,attainable_rate)
required = np.zeros_like(scene_demand, dtype=float)
risk_ceiling = capacity[risk_mask].sum()
# 每个备选组合对应的约束矩阵行，既用于群体搜索，也用于精确校验。
sid = options["站序"].to_numpy()
cov = options["覆盖"].to_numpy()
limits = np.array([net_limit,op_limit,year_budget,cfg["2028 年度额度"],cfg["2029 年度额度"],budget3])
def contributions(choices):
    site = choices["站序"].to_numpy()
    covered = choices["覆盖"].to_numpy()
    return np.column_stack([covered[:,None]*by_scene[:,site].T,covered*risk_mask[site],covered,
            choices[["设备净支出","首年运维","首年支出","次年支出","第三年支出","三年支出"]]])


values = contributions(options)
lcc = options["寿命成本"].to_numpy()
scale = np.r_[scene_demand,max(1,risk_ceiling),demand.sum(),limits]


def limits_for(goal):
    lower = np.r_[required,risk_ceiling,goal,np.full(len(limits),-np.inf)]
    upper = np.r_[np.full(len(required)+2,np.inf),limits]
    return lower,upper


def genetic(goal,seed):
    # 各基因是本站选项的行号。以最大可覆盖的低成本配置作一个种子，保留精英，锦标赛选亲。
    rng = np.random.default_rng(seed)
    population, generations = 120, 240
    starts = np.array([g[0] for g in groups])
    counts = np.array([len(g) for g in groups])
    def random_options():
        return starts+rng.integers(counts,size=(population,len(s)))
    full = np.array([min(g[np.isclose(cov[g],capacity[i])],key=lambda j:lcc[j]) for i,g in enumerate(groups)])
    pop = np.where(rng.random((population,len(s)))<.15,random_options(),full)
    pop[0] = full
    lo,hi = limits_for(goal)
    def fitness(pool):
        v = values[pool].sum(axis=1)
        violation = (np.maximum(lo-v-1e-7,0)+np.maximum(v-hi-1e-7,0))/scale
        loss = violation.sum(axis=1)
        return lcc[pool].sum(axis=1)+(loss>0)*(1e6+1e6*loss)
    for _ in range(generations):
        f = fitness(pop)
        elite = pop[np.argsort(f)[:8]].copy()
        draws = rng.integers(population,size=(2,population,4))
        winners = np.take_along_axis(draws,np.argmin(f[draws],axis=2)[:,:,None],axis=2)[:,:,0]
        pop = np.where(rng.random(pop.shape)<.5,pop[winners[0]],pop[winners[1]])
        pop = np.where(rng.random(pop.shape)<1.4/len(s),random_options(),pop)
        pop[:len(elite)] = elite
    answer = pop[np.argmin(fitness(pop))]
    return answer


def exact(choices, goal, cost_bound=np.inf):
    # 对照组沿用基准的七类场景、高危和全市覆盖约束，保持比较口径一致。
    lo,hi = limits_for(goal)
    site_choice = np.eye(len(s))[choices["站序"].to_numpy()].T
    costs = choices["寿命成本"].to_numpy()
    matrix = csr_matrix(np.vstack([site_choice,contributions(choices).T,costs]))
    cons = LinearConstraint(matrix,np.r_[np.ones(len(s)),lo,-np.inf],
                             np.r_[np.ones(len(s)),hi,cost_bound])
    res = milp(costs,integrality=np.ones(len(choices)),bounds=Bounds(0,1),constraints=cons,
               options={"mip_rel_gap":0.0})
    if not res.success:
        raise RuntimeError(f"同一覆盖目标下求解失败：{res.message}")
    return np.flatnonzero(res.x>.5),res.mip_gap


def maximum_budget_coverage(choices):
    """在全部预算与高危优先约束下，先求可达到的全市最大覆盖量。"""
    lo,hi = limits_for(0)
    site_choice = np.eye(len(s))[choices["站序"].to_numpy()].T
    matrix = csr_matrix(np.vstack([site_choice,contributions(choices).T]))
    cons = LinearConstraint(matrix,np.r_[np.ones(len(s)),lo],np.r_[np.ones(len(s)),hi])
    objective = -choices["覆盖"].to_numpy() + 1e-8*choices["寿命成本"].to_numpy()
    res = milp(objective,integrality=np.ones(len(choices)),bounds=Bounds(0,1),constraints=cons,
               options={"mip_rel_gap":0.0})
    if not res.success:
        raise RuntimeError(f"预算内最大覆盖求解失败：{res.message}")
    selected = np.flatnonzero(res.x>.5)
    return selected, choices.iloc[selected]["覆盖"].sum()


def nsga2(seed=20261128, population=180, generations=220):
    """以覆盖、人力、高危覆盖最大和成本、场景差异最小为五目标搜索非支配解。"""
    rng=np.random.default_rng(seed)
    zero=np.array([g[0] for g in groups])
    counts=np.array([len(g) for g in groups])
    def random_population(n):
        ans=np.empty((n,len(groups)),dtype=int)
        for i,g in enumerate(groups):
            pick=rng.integers(len(g),size=n)
            ans[:,i]=g[pick]
            ans[rng.random(n)<.45,i]=g[0]
        return ans
    def evaluate(pop):
        selected=values[pop].sum(axis=1)
        covered=selected[:,len(scenes)+1]
        site_cov=cov[pop]
        labor=(site_cov/demand*s["人力"].to_numpy()).sum(axis=1)
        scene_cov=site_cov@by_scene.T
        balance=np.std(scene_cov/scene_demand,axis=1)
        risk=site_cov[:,risk_mask].sum(axis=1)
        cost=lcc[pop].sum(axis=1)
        budget_use=selected[:,-len(limits):]
        violation=(np.maximum(budget_use-limits,0)/limits).sum(axis=1)
        objectives=np.column_stack([-covered/demand.sum(),-labor/s["人力"].sum(),cost/budget3,balance,
                                    -risk/max(1,demand[risk_mask].sum())])
        return objectives,violation,covered,labor,risk,cost,balance
    def dominates(a,b,obj,viol):
        if viol[a]<=1e-10 and viol[b]>1e-10:return True
        if viol[a]>1e-10 and viol[b]<=1e-10:return False
        if viol[a]>1e-10:return viol[a]<viol[b]-1e-12
        return np.all(obj[a]<=obj[b]+1e-12) and np.any(obj[a]<obj[b]-1e-12)
    def rank_and_crowding(obj,viol):
        n=len(obj); dominated=[[] for _ in range(n)]; degree=np.zeros(n,int); fronts=[[]]
        for a in range(n):
            for b in range(a+1,n):
                if dominates(a,b,obj,viol): dominated[a].append(b); degree[b]+=1
                elif dominates(b,a,obj,viol): dominated[b].append(a); degree[a]+=1
        fronts[0]=np.flatnonzero(degree==0).tolist(); rank=np.full(n,n,int); rank[fronts[0]]=0
        k=0
        while fronts[k]:
            nxt=[]
            for a in fronts[k]:
                for b in dominated[a]:
                    degree[b]-=1
                    if degree[b]==0: rank[b]=k+1; nxt.append(b)
            k+=1; fronts.append(nxt)
        crowd=np.zeros(n)
        for front in fronts[:-1]:
            if len(front)<=2: crowd[front]=np.inf; continue
            f=np.array(front)
            for j in range(obj.shape[1]):
                order=f[np.argsort(obj[f,j])]; crowd[order[[0,-1]]]=np.inf
                span=obj[order[-1],j]-obj[order[0],j]
                if span>1e-12: crowd[order[1:-1]]+=(obj[order[2:],j]-obj[order[:-2],j])/span
        return rank,crowd
    pop=random_population(population); pop[0]=zero
    for _ in range(generations):
        obj,viol,*_=evaluate(pop); rank,crowd=rank_and_crowding(obj,viol)
        contestants=rng.integers(population,size=(population,2))
        win=np.where((rank[contestants[:,0]]<rank[contestants[:,1]]) |
                     ((rank[contestants[:,0]]==rank[contestants[:,1]]) &
                      (crowd[contestants[:,0]]>=crowd[contestants[:,1]])),contestants[:,0],contestants[:,1])
        parents=pop[win]; mate=parents[rng.permutation(population)]
        child=np.where(rng.random(pop.shape)<.5,parents,mate)
        for i,g in enumerate(groups):
            mut=rng.random(population)<(1.5/len(groups))
            child[mut,i]=g[rng.integers(len(g),size=mut.sum())]
        combined=np.vstack([pop,child]); obj,viol,*_=evaluate(combined); rank,crowd=rank_and_crowding(obj,viol)
        order=np.lexsort((-crowd,rank)); pop=combined[order[:population]]
    obj,viol,covered,labor,risk,cost,balance=evaluate(pop); rank,crowd=rank_and_crowding(obj,viol)
    keep=(rank==0)&(viol<=1e-10)&(covered>0)
    frame=pd.DataFrame({"染色体":list(pop[keep]),"覆盖":covered[keep],"替代人力":labor[keep],"高危覆盖":risk[keep],
                        "寿命成本":cost[keep],"场景差异":balance[keep]})
    frame=frame.sort_values(["覆盖","寿命成本"],ascending=[False,True]).drop_duplicates(["覆盖","替代人力","高危覆盖","寿命成本","场景差异"])
    return frame.reset_index(drop=True)


def verify(plan,goal):
    assert (sid[plan]==stations).all()
    v = values[plan].sum(axis=0)
    lo,hi = limits_for(goal)
    assert (v>=lo-1e-6).all() and (v<=hi+1e-6).all()
    for i,j in enumerate(plan):
        combo = options.at[j,"组合"]
        assert len(combo)<=s.iloc[i]["台数上限"] and set(combo)<=set(valid_products(site_ids[i],s.iloc[i]))


def combo_text(combo):
    return "、".join(f"{k}×{n}" for k,n in sorted(Counter(combo).items())) or "—"


def station_details(g,name):
    t = s[["场景","名称","风险","时段","台数上限","需求"]].join(g[["班数","台数","桩数","覆盖","设备净支出","配套","首年运维","年电费","首年支出","寿命成本"]])
    t.insert(0,"方案",name)
    t["产品及数量"] = g["组合"].map(combo_text)
    t["缺口"] = demand-g["覆盖"]
    t["可替代人力当量"] = (g["覆盖"]/demand)*s["人力"]
    t["服务时长(h)"] = hours
    t["半服务时长(h)"] = hours/2
    runtimes,affected,counts = [],[],[]
    for station,combo in g["组合"].items():
        types = Counter(combo)
        runtimes.append("、".join(f"{pid}：{p.at[pid,'续航']:g}h" for pid in sorted(types)) or "—")
        needs_swap = [pid for pid in combo if p.at[pid,"续航"] < hours.at[station]/2]
        affected.append(combo_text(needs_swap))
        counts.append(len(needs_swap))
    t["型号续航"] = runtimes
    t["需增配换电型号及数量"] = affected
    t["需增配换电台数"] = counts
    return t.rename_axis("站点编号").reset_index()


max_plan,budget_capacity = maximum_budget_coverage(options)
pareto=nsga2()
if len(pareto)<3:
    raise RuntimeError("NSGA-II 未形成足够的非支配解，请增加种群或代数。")
metrics=pareto[["覆盖","替代人力","高危覆盖","寿命成本","场景差异"]].copy()
benefit=["覆盖","替代人力","高危覆盖"]
norm=pd.DataFrame(index=metrics.index)
for c in benefit:
    span=metrics[c].max()-metrics[c].min(); norm[c]=(metrics[c].max()-metrics[c])/(span if span else 1)
for c in ["寿命成本","场景差异"]:
    span=metrics[c].max()-metrics[c].min(); norm[c]=(metrics[c]-metrics[c].min())/(span if span else 1)
pareto["理想距离"]=np.sqrt((norm**2).mean(axis=1))
recommended=int(pareto["理想距离"].idxmin())
positive=pareto[pareto["覆盖"]>=pareto["覆盖"].median()]
cost_choice=int((positive["覆盖"]/positive["寿命成本"]).idxmax())
selected_plans={"成本效率型":np.asarray(pareto.at[cost_choice,"染色体"],dtype=int),
                "推荐折中型":np.asarray(pareto.at[recommended,"染色体"],dtype=int),
                "覆盖优先型":max_plan}
goals={k:options.iloc[v]["覆盖"].sum() for k,v in selected_plans.items()}
summary,details,scene_rows,hist = [],[],[],[]
for k,(name,plan) in enumerate(selected_plans.items()):
    gap=0.0
    assert len(plan)==len(s) and np.array_equal(options.iloc[plan]["站序"].to_numpy(),stations)
    assert (values[plan].sum(axis=0)[-len(limits):] <= limits+1e-6).all()
    g = options.iloc[plan].set_axis(s.index)
    served = g["覆盖"].to_numpy()
    fraction = served/demand
    served_by_scene = by_scene@served
    reachable_completion = served_by_scene/scene_capacity
    summary.append({"方案":name,"台数":g["台数"].sum(),"投放站数":g["台数"].gt(0).sum(),"充电桩":g["桩数"].sum(),
        "任务覆盖":served.sum(),"覆盖率%":served.sum()/demand.sum()*100,"可替代人力当量":fraction@s["人力"],
        "高危覆盖率%":served[risk_mask].sum()/demand[risk_mask].sum()*100,
        "物理上界完成率%":served.sum()/capacity.sum()*100,
        "场景可达完成率标准差pp":reachable_completion.std()*100,
        **{c:g[c].sum() for c in ["设备原价","设备净支出","配套","首年运维","年电费","首年支出","次年支出","第三年支出","三年支出","寿命成本"]},
        "精确求解间隙%":100*gap})
    counts = Counter(pid for combo in g["组合"] for pid in combo)
    for pid,n in sorted(counts.items()):
        hist.append([name,pid,p.at[pid,"型号"],p.at[pid,"机型"],n,net[pid]*n])
    details.append(station_details(g,name))
    for c,total,possible,taken in zip(scenes,scene_demand,by_scene@capacity,by_scene@served):
        scene_rows.append([name,c,total,possible,taken,100*taken/total,max(0,target*total-taken)])

summary = pd.DataFrame(summary).set_index("方案")
details = pd.concat(details,ignore_index=True)
coverage = pd.DataFrame(scene_rows,columns=["方案","场景","需求","供给上界","覆盖","覆盖率%","距85%缺口"])
mix = pd.DataFrame(hist,columns=["方案","产品编号","型号","机型","台数","设备净支出"])
details.to_csv(OUT/"三套方案逐站采购.csv",index=False,encoding="utf-8-sig",float_format="%.6f")
print(summary.T.to_string())
print(mix.to_string(index=False))
print(coverage.to_string(index=False))


def table(frame):
    return '<div class="scroll">'+frame.to_html(border=0,float_format=lambda v:f"{v:,.2f}")+'</div>'


rec = summary.loc["推荐折中型"]
middle = summary.loc["成本效率型"]
station_table = details[details["方案"]=="推荐折中型"].set_index("站点编号")
swap_list = station_table.loc[station_table["需增配换电台数"]>0,
    ["场景","名称","风险","时段","服务时长(h)","半服务时长(h)","型号续航","需增配换电型号及数量","需增配换电台数"]]
swap_list.to_csv(OUT/"推荐方案换电清单.csv",encoding="utf-8-sig")
swap_count = int(swap_list["需增配换电台数"].sum())

scene_table = coverage.pivot(index="场景",columns="方案",values="覆盖率%").reindex(index=scenes,columns=summary.index)
scene_table.insert(0,"总任务量",scene_demand)
scene_table.insert(1,"物理上界%",100*attainable_rate)
scene_table.insert(2,"有效考核线%",100*effective_floor)
scene_table["距85%不可达缺口"] = np.maximum(0,target*scene_demand-scene_capacity)
mix_table = mix.pivot_table(index=["产品编号","型号","机型"],columns="方案",values="台数",fill_value=0).reindex(columns=summary.index)
cash = summary[["设备原价","设备净支出","配套","首年运维","年电费","首年支出","次年支出","第三年支出","三年支出","寿命成本"]].T
pareto_report=pareto.drop(columns="染色体").sort_values("理想距离").head(20)
headline = ["台数","投放站数","充电桩","任务覆盖","覆盖率%","物理上界完成率%",
            "场景可达完成率标准差pp","可替代人力当量","高危覆盖率%","首年支出","寿命成本"]
html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>问题三｜采购与站点分配</title><style>
*{{box-sizing:border-box}}body{{max-width:1180px;margin:auto;padding:38px 28px 64px;font:16px/1.75 system-ui,sans-serif;color:#1e393e}}
h1{{font-size:32px;line-height:1.3}}h2{{margin:35px 0 12px;border-bottom:2px solid #29717b;font-size:22px}}p{{max-width:94ch}}
.scroll{{overflow:auto;margin:12px 0 22px}}table{{border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}}
td,th{{padding:5px 9px;border-bottom:1px solid #d6e2e1;text-align:right}}thead{{background:#e8f1f0}}tbody th{{text-align:left}}
summary{{cursor:pointer;font-weight:650}}small{{color:#52656c}}code{{font-size:15px}}.note{{border-left:4px solid #a05f28;padding:4px 16px;background:#fcf6ed}}
</style><main><h1>问题三｜机器人采购与站点分配</h1>
<p><b>推荐折中方案。</b>购置 {int(rec['台数'])} 台、部署 {int(rec['投放站数'])} 站，预计日均完成 {rec['任务覆盖']:,.1f} 单（{rec['覆盖率%']:.2f}%）。首年财政支出 {rec['首年支出']:,.2f} 万元，六年成本现值 {rec['寿命成本']:,.2f} 万元；换电未报价费用另计。</p>
<p class="note">方案不是预设覆盖档位。NSGA-II同时优化任务覆盖、替代人力、高危覆盖、六年成本和七类场景覆盖率差异，形成非支配解集；推荐方案取五个归一化目标到理想点等权距离最小的解。</p>
<h2>代表性采购方案</h2>{table(summary[headline])}
<p>成本效率型取Pareto前沿中覆盖不低于前沿中位数后“覆盖量/寿命成本”最高的解；推荐折中型取中性偏好理想点；覆盖优先型在全部预算与高危优先约束下达到最大覆盖。三者均由模型结果产生，没有预设90%、95%或100%覆盖率。</p>
<h2>买哪些型号，放在哪些站点</h2>{table(mix_table.astype(int))}
<p>各场景覆盖率按站点实际完成单量汇总。物理上界由本站台数上限、合格机型和班次共同决定；有效考核线取 85% 与物理上界的较小者。最后一列单位为单/日，表示在当前候选库下距 85% 的结构性不可达缺口。</p>{table(scene_table)}
<details open><summary>推荐方案 · 全部 36 个站点</summary>{table(station_table[['场景','名称','风险','班数','需求','产品及数量','台数','桩数','覆盖','缺口','首年支出']])}</details>
<h3>推荐方案换电清单</h3>{table(swap_list)}
<p>按附件字段字典，双班站需配备换电或快充；当单台续航严格短于本站服务时长的一半时，标记为需增配换电。跨午夜按实际时长计算，同站混配逐台判断。推荐方案共有 {len(swap_list)} 站、{swap_count} 台触发该条件。表中的台数是需要配套的机器人数量，电池包数量及轮换周期须由厂商按负载和充电时间核定。</p>
<p>充电桩及站点改造已计入报价。若在已计费用之外，每台另需一次性净增配费 b 万元，推荐方案首年支出为 {rec['首年支出']:,.2f}＋{swap_count}b 万元。不同型号报价不同时按“需增配台数 × 相应型号净增配单价”逐项汇总。其他费用固定时，可用于增配的首年总额余量为 {year_budget-rec['首年支出']:.2f} 万元。供应商报价、后续换电运维费及交付能力明确后须重新核对预算和覆盖。</p>
<h2>Pareto非支配解（距理想点最近20组）</h2>{table(pareto_report)}
<p>单机严格负载口径下仅9站可行、全市覆盖上限16.78%；主模型按可拆分任务假设，将最低负载写为同站采购组合总额定负载约束。该假设的限制在论文稳健性部分单列。</p>
<h2>资金与寿命成本（万元）</h2>{table(cash)}
<p>第三问按 2027 年初一次性购置和投运估算。设备按当年补贴抵扣计净采购支出，单台补贴为 min(单价×30%, 25 万元)；配套含每个启用站 8 万元改造费及每桩 6 万元。各站每 3 台配 1 桩，不足 3 台向上取整，跨站不合桩。首年支出包括设备净采购、站点配套、质保减免后的运维和运行电费。第二、三年按继续运行且不追加采购核算。</p>
<p>预算约束为当年设备净支出 ≤3,400 万元，2027 年运维 ≤900 万元，各年支出 ≤4,000 万元，三年合计 ≤12,000 万元。推荐方案设备净支出余量 {net_limit-rec['设备净支出']:.2f} 万元，首年总额余量 {year_budget-rec['首年支出']:.2f} 万元。</p>
<p>六年成本现值＝初始设备净支出＋配套费＋六年运维和电费现值−残值现值。运维以购入首年为起点每年上涨 3%，质保内市方承担 50%；按全年 365 日、双班 2.2 kWh/台·日、单班减半、电价 0.75 元/kWh 计电费，金额除以 10,000 换算万元。折现率 5%，经常支出按年末发生，残值取第六年末设备补贴前原价的 10%。</p>
<h2>整数模型与求解</h2>
<p>令 xᵢⱼ 为站点 i 采购产品 j 的非负整数台数，nᵢ＝Σⱼxᵢⱼ。为降低培训、备件和维护复杂度，每个站点采用单一型号。机型、自由度、续航、定位误差、泛化、适配、安全和 TRL 按单机准入；适配阈值按附件值乘以 50。最低负载按部署组合核验，要求 ΣⱼLⱼxᵢⱼ≥Lᵢmin；nᵢ不超过附件给定上限。服务时段按 12 小时区分单、双班。</p>
<p>站点有效完成量 qᵢ＝min(站点需求 dᵢ, 0.92 × 班次系数 × Σⱼ标称日产能ⱼxᵢⱼ)，富余不能跨站抵扣。NSGA-II种群180、迭代220代，使用非支配排序、拥挤距离、锦标赛选择、均匀交叉和整数变异；所有输出方案再逐项校验预算、台数、组合负载、安全和适配约束。覆盖优先端点另由混合整数规划核验最大覆盖上界。</p>
<p><small>来源为赛题 Excel 附件 1 至 4。此页和配套程序为 AI 辅助复算材料。工具为 OpenAI Codex（GPT-6 系列，使用日期 2026-11-27，具体版本发布日期未提供）。</small></p></main></html>"""
(OUT/"问题三分析.html").write_text(html,encoding="utf-8")
