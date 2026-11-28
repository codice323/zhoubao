# 本程序及代码是在 AI 工具辅助下完成的。
# OpenAI Codex，GPT-6 系列；使用日期 2026-11-27，具体版本发布日期未提供。
"""python 复算.py [附件.xlsx]。依赖 numpy、pandas、scipy、openpyxl。"""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from attachment_schema import apply_product_corrections, read_sites

out = Path(__file__).resolve().parent
book = Path(sys.argv[1]) if len(sys.argv)>1 else next(out.parent.glob("统一赛题*/附件.xlsx"))
p,_,m,h = [pd.read_excel(book,sheet_name=i,header=1,index_col=0) for i in range(1,5)]
s = read_sites(book)
p.columns = ["型号","机型","厂商","自由度","负载","速度","续航","误差","感知","泛化","IP","防爆","单价","运维","质保","TRL","产能"]
p = apply_product_corrections(p)
s = s.rename(columns={"任务量":"需求","台数上限":"台数","最低负载":"负载","最低自由度":"自由度",
                      "最低续航":"续航","最大误差":"误差","最低泛化":"泛化","最低适配":"适配","接受机型":"机型"})
cfg = pd.read_excel(book,sheet_name=5,header=1).set_index("参数名称")["取值"]
years = (2027,2028,2029)
prices = np.array([cfg[f"技术降价系数（{y}）"] for y in years])
subsidies = np.array([cfg[f"{y} 年购置补贴比例"] for y in years])
budgets = np.array([cfg[f"{y} 年度额度"] for y in years])
wages = np.array([1,cfg["人力成本上涨系数（2028）"],cfg["人力成本上涨系数（2029）"]])
rate,life = cfg["折现率"],int(cfg["设备设计寿命"])
disc = (1+rate)**(-np.arange(1,life+1,dtype=float))
op = np.array([p["运维"]*cfg["运维成本年增系数"]**a*(1-cfg["质保期内运维减免"]*(p["质保"]>a)) for a in range(life)])
I,J=len(s),len(p)
site_cap = s["台数"].to_numpy(dtype=int)
scene = s["场景"].to_numpy()
risky = s["风险"].isin(["R4","R5"]).to_numpy()
def shift(window):
    if window=="24小时":
        return 2
    def minute(t):
        a,b=map(int,t.split(":"))
        return 60*a+b
    a,b=window.split("-")
    return 1 if (minute(b)-minute(a))%1440<=720 else 2

shifts = s["时段"].map(shift).to_numpy()
unitcap = np.outer(shifts/2,p["产能"])*cfg["单台日均产能折算系数"]
energy = shifts/2*cfg["单台日均能耗"]*365*cfg["电价"]/10000
eligible = np.zeros((I,J),dtype=bool)
for i,(sid,r) in enumerate(s.iterrows()):
    req = h.loc[r["风险"]]
    ip = req["最低防护等级"]
    ok = (p["机型"].isin(r["机型"].split(";")) & (p["误差"]<=r["误差"]) & (m.loc[sid,p.index]>=r["适配"])
          & (p["IP"].str[2]>=ip[2]) & (p["IP"].str[3]>=ip[3]) & (p["TRL"]>=req["最低TRL"]))
    for k in ["自由度","续航","泛化"]:
        ok &= p[k]>=r[k]
    if req["是否强制防爆认证"].startswith("是") or (r["风险"]=="R4" and "化工" in r["名称"]):
        ok &= p["防爆"].eq("是")
    eligible[i] = ok
assert (I,J)==(36,48)
pile_size = int(cfg["充电桩配比"])
pile_price,site_fee = cfg["充电桩单价"],cfg["单站配套改造费"]
qbase = s["需求"].to_numpy()


@dataclass(frozen=True)
class Case:
    name: str
    price: float = 1
    tech: bool = True
    taper: bool = True
    load: tuple = (1,1,1)


def inputs(case):
    gross = (prices if case.tech else np.ones(3))[:,None]*p["单价"].to_numpy()*case.price
    sub = (subsidies if case.taper else np.repeat(subsidies[0],3))[:,None]
    net = gross-np.minimum(gross*sub,cfg["单台补贴上限"])
    demand = np.outer(case.load,qbase)
    return gross,net,demand


def ceilings(demand,lock,locked_years):
    best = np.where(eligible,unitcap,0).max(axis=1)
    upper = np.minimum(demand,site_cap*best)
    if lock is not None:
        old = lock[:locked_years].sum(axis=0)
        possible = (old*unitcap).sum(axis=1)+(site_cap-old.sum(axis=1))*best
        upper[locked_years:] = np.minimum(demand[locked_years:],possible)
    return upper


def optimize(case,lock=None,immediate=False,locked_years=2):
    gross,net,demand=inputs(case)
    ceiling=ceilings(demand,lock,locked_years)
    bounds_lo,bounds_hi,ints,obj=[],[],[],[]
    def var(low,up,integer=0,cost=0):
        k=len(obj)
        bounds_lo.append(low); bounds_hi.append(up); ints.append(integer); obj.append(cost)
        return k
    # 同站按可用产能及全年度成本删除严格被支配的型号；在役型号始终保留。
    allowed=eligible.copy()
    for i in range(I):
        js=np.flatnonzero(eligible[i])
        clipped=np.minimum(unitcap[i],demand[:,i].max())
        properties=np.column_stack([-clipped,net.T,(net-gross*cfg["残值率"]*disc[-1]+disc@op).T,op.T])
        for j in js:
            if lock is not None and lock[:locked_years,i,j].sum()>0:
                continue
            diff=properties[js]-properties[j]
            if ((diff<=1e-10).all(axis=1)&(diff< -1e-10).any(axis=1)).any():
                allowed[i,j]=False
    rows=[]; lower=[]; upper=[]
    def row(values,lo=-np.inf,hi=np.inf):
        rows.append(values); lower.append(lo); upper.append(hi)
    x={}; q={}; act={}; pile={}
    cash=[{} for _ in years]; purchases=[{} for _ in years]; om0={}
    for t in range(3):
        d0=(1+rate)**-t
        for i in range(I):
            js=np.flatnonzero(allowed[i])
            for j in js:
                low,up=0,site_cap[i]
                if lock is not None and t<locked_years:
                    low=up=lock[t,i,j]
                cost=net[t,j]+disc@(op[:,j]+energy[i])-gross[t,j]*cfg["残值率"]*disc[-1]
                k=x[t,i,j]=var(low,up,1,cost*d0)
                purchases[t][k]=net[t,j]
                for u in range(t,3):
                    cash[u][k]=(net[t,j] if t==u else 0)+op[u-t,j]+energy[i]
                if t==0:
                    om0[k]=op[0,j]
            # 累计配套。目标和预算只收本年相对上年的增量。
            future_discount=(1+rate)**-(t+1) if t<2 else 0
            a=act[t,i]=var(0,1,1,site_fee*(d0-future_discount))
            b=pile[t,i]=var(0,int(np.ceil(site_cap[i]/pile_size)),1,pile_price*(d0-future_discount))
            for k,c in ((a,site_fee),(b,pile_price)):
                cash[t][k]=c
                if t<2:
                    cash[t+1][k]=-c
            # 覆盖一单位任务按本站人工成本占比折算年度社会收益；高危站收益权重提高25%。
            benefit=d0*wages[t]*s.iloc[i]["人工成本"]/max(demand[t,i],1)*(1.25 if risky[i] else 1)
            v=q[t,i]=var(0,demand[t,i],cost=-benefit)
            stock={x[u,i,j]:1 for j in js for u in range(t+1)}
            row({**stock,a:-site_cap[i]},hi=0)
            row({**stock,a:-1},lo=0)
            # 站点一旦投放，历年累计在役机器人的总额定负载须达到附件 2 最低负载。
            row({**{x[u,i,j]:p.iloc[j]["负载"] for j in js for u in range(t+1)},a:-s.iloc[i]["负载"]},lo=0)
            row({**stock,b:-pile_size},lo=1-pile_size,hi=0)
            row({**{x[u,i,j]:-unitcap[i,j] for j in js for u in range(t+1)},v:1},hi=0)
        # 题面未规定年度覆盖率路径；覆盖由成本、人工替代收益和高危权重共同决定。
        row(cash[t],hi=budgets[t])
        row(purchases[t],hi=budgets[t]*cfg["采购支出占比上限"])
    row(om0,hi=cfg["首年运维预算上限"])
    row({k:sum(a.get(k,0) for a in cash) for k in set().union(*cash)},hi=cfg["专项资金总额"])
    rr,cc,dd=[],[],[]
    for idx,items in enumerate(rows):
        for k,v in items.items():
            rr.append(idx); cc.append(k); dd.append(v)
    mat=csr_matrix((dd,(rr,cc)),shape=(len(rows),len(obj)))
    constraints = [LinearConstraint(mat,lower,upper)]
    def solve(objective):
        # 连续固定整数位后，极窄的成本约束可能被 HiGHS 的预处理误判为不可行。
        for presolve in (True,False):
            result = milp(objective, integrality=ints, bounds=Bounds(bounds_lo,bounds_hi),
                          constraints=constraints, options={"mip_rel_gap":0.0, "time_limit":90, "presolve":presolve})
            if result.status != 2:
                break
        if not result.success:
            raise RuntimeError(f"{case.name}：{result.message}")
        return result

    def purchases_from(solution):
        plan = np.zeros((3,I,J),dtype=int)
        for key,k in x.items():
            plan[key] = round(solution[k])
        return plan

    cheapest = solve(obj)
    plan = purchases_from(cheapest.x)
    if lock is not None:
        assert np.array_equal(plan[:locked_years],lock[:locked_years])
    return plan,cheapest.mip_gap


def ledger(case,plan):
    gross,net,demand=inputs(case)
    stocks=np.cumsum(plan,axis=0); totals=stocks.sum(axis=2)
    assert (plan>=0).all() and not plan[:,~eligible].any() and (totals<=site_cap).all()
    active=totals>0
    assert (((stocks*p["负载"].to_numpy()).sum(axis=2)+1e-6>=s["负载"].to_numpy()) | ~active).all()
    served=np.minimum(demand,(stocks*unitcap).sum(axis=2))
    cash=[]; details=[]; scenes=[]
    previous_infra=np.zeros(I); pv=0; labor_pv=0
    for t,y in enumerate(years):
        additions=plan[t]
        qty=additions.sum(axis=0)
        sites=totals[t]>0; chargers=(totals[t]+pile_size-1)//pile_size
        current_infra=sites*site_fee+chargers*pile_price
        infra=current_infra-previous_infra; previous_infra=current_infra
        buy=net[t]@qty
        maint=sum(plan[u].sum(axis=0)@op[t-u] for u in range(t+1))
        power=totals[t]@energy
        annual=buy+infra.sum()+maint+power
        assert annual<=budgets[t]+1e-5 and buy<=budgets[t]*cfg["采购支出占比上限"]+1e-5
        assert t or maint<=cfg["首年运维预算上限"]+1e-5
        pv+=(buy+infra.sum()+disc@op@qty+disc.sum()*(additions.sum(axis=1)@energy)
             -gross[t]@qty*cfg["残值率"]*disc[-1])/(1+rate)**t
        labor=(served[t]/demand[t])@(s["人工成本"].to_numpy()*wages[t])
        labor_pv+=labor/(1+rate)**(t+1)
        cash.append([case.name,y,qty.sum(),totals[t].sum(),sites.sum(),chargers.sum(),demand[t].sum(),served[t].sum(),
                     100*served[t].sum()/demand[t].sum(),gross[t]@qty-buy,buy,infra.sum(),maint,power,annual,labor])
        for i, sid in enumerate(s.index):
            def mix(counts):
                return "、".join(f"{p.index[j]}×{counts[j]}" for j in np.flatnonzero(counts)) or "—"
            details.append([case.name,y,sid,scene[i],s.iloc[i]["名称"],mix(additions[i]),mix(stocks[t,i]),
                            additions[i].sum(),totals[t,i],chargers[i],demand[t,i],served[t,i],demand[t,i]-served[t,i]])
        for c in pd.unique(scene):
            mask=scene==c
            ds=demand[t,mask].sum(); qs=served[t,mask].sum()
            scenes.append([case.name,y,c,ds,qs,qs/ds*100,max(0,.85*ds-qs)])
    annual=pd.DataFrame(cash,columns=["情景","年度","新增台数","在役台数","投放站数","累计充电桩","需求","覆盖单/日",
                 "覆盖率%","补贴","设备净支出","新增配套","运维","电费","年度支出","人工成本替代上界"])
    assert annual["年度支出"].sum()<=cfg["专项资金总额"]+.00001
    summary={"情景":case.name,"逐年新增":"/".join(annual["新增台数"].astype(str)),"期末台数":totals[-1].sum(),
        "期末覆盖率%":annual.iloc[-1]["覆盖率%"],"期末缺口":(demand[-1]-served[-1]).sum(),
        "三年支出":annual["年度支出"].sum(),"寿命成本现值":pv,"三年人工替代额现值上界":labor_pv}
    return annual,summary,details,scenes


base=Case("基准滚动")
cases=[base,Case("单价−15%",.85),Case("单价+15%",1.15),
       Case("无技术降价",tech=False),Case("补贴维持30%",taper=False),
       Case("价格补贴均冻结",tech=False,taper=False),
       Case("任务量−20%",load=(.8,)*3),Case("任务量+20%",load=(1.2,)*3),
       Case("2029任务−20%",load=(1,1,.8)),Case("2029任务+20%",load=(1,1,1.2))]
outputs=[]; detail_rows=[]; scene_rows=[]; ledgers=[]; plans={}
for case in cases:
    lock=plans[base.name] if case.name.startswith("2029") else None
    a,gap=optimize(case,lock)
    plans[case.name]=a
    annual,result,rows,scenes=ledger(case,a)
    result["求解间隙%"]=100*gap
    outputs.append(result); detail_rows.extend(rows); scene_rows.extend(scenes); ledgers.append(annual)
    print(result,flush=True)
annual=pd.concat(ledgers,ignore_index=True)
summary=pd.DataFrame(outputs).set_index("情景")
summary["较基准支出变化"]=summary["三年支出"]-summary.at[base.name,"三年支出"]
details=pd.DataFrame(detail_rows,columns=["情景","年度","站点","场景","名称","新增型号及台数","在役型号及台数","新增台数",
    "在役台数","累计充电桩","需求","已覆盖","缺口"])
scene_stats=pd.DataFrame(scene_rows,columns=["情景","年度","场景","需求","已覆盖","覆盖率%","距85%缺口"])
annual.to_csv(out/"年度采购与预算.csv",index=False,float_format="%.6f",encoding="utf-8-sig")
details.to_csv(out/"逐站滚动采购.csv",index=False,float_format="%.6f",encoding="utf-8-sig")

def table(frame):
    return '<div class="scroll">'+frame.to_html(border=0,float_format=lambda v:f"{v:,.2f}")+"</div>"


def change_sites(name,y):
    d=details[(details["情景"]==name)&(details["年度"]==y)&(details["新增台数"]>0)]
    return "、".join(d["站点"]+"（"+d["新增型号及台数"]+"）")


baseline=annual[annual["情景"]==base.name].set_index("年度")
view=["逐年新增","期末台数","期末覆盖率%","期末缺口","三年支出","较基准支出变化","寿命成本现值"]
fixed_checks=[]
for case in cases:
    _,res,_,_=ledger(case,plans[base.name])
    fixed_checks.append([case.name,res["期末覆盖率%"],summary.at[case.name,"期末覆盖率%"],res["期末缺口"],summary.at[case.name,"期末缺口"]])
fixed=pd.DataFrame(fixed_checks,columns=["情景","照原清单覆盖率%","重算覆盖率%","照原清单缺口","重算缺口"]).set_index("情景")

# 打包离线静态图，不需要网络字体或脚本。
import base64
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
fonts={f.name for f in font_manager.fontManager.ttflist}
for family in ["Hiragino Sans GB","PingFang SC","Microsoft YaHei","Noto Sans CJK SC","SimHei"]:
    if family in fonts:
        plt.rcParams["font.family"]=family
        break
fig,ax=plt.subplots(figsize=(8.6,3.6),layout="constrained")
plt.rcParams["axes.unicode_minus"]=False
impact=summary.loc[[c.name for c in cases[1:8]],"较基准支出变化"].sort_values()
bars=ax.barh([k.replace("−","-") for k in impact.index],impact,color=["#367c75" if v<0 else "#ab6234" for v in impact])
ax.axvline(0,color="#6d7779",linewidth=.8)
for bar,v in zip(bars,impact):
    ax.text(v+(8 if v>=0 else -8),bar.get_y()+bar.get_height()/2,f"{v:+.1f}",va="center",ha="left" if v>=0 else "right")
ax.set_xlim(impact.min()-100,impact.max()+100)
ax.set_xlabel("三年财政支出相对基准的变化（万元）")
ax.spines[["top","right","left"]].set_visible(False)
pic=io.BytesIO()
fig.savefig(pic,format="png",dpi=150,bbox_inches="tight"); plt.close(fig)
chart=base64.b64encode(pic.getvalue()).decode()
first=plans[base.name][0].sum(axis=0)
buy2027="、".join(f"{p.index[j]} × {first[j]}" for j in np.flatnonzero(first))
scenario_names=[c.name for c in cases[1:8]]
branch_names=["2029任务−20%",base.name,"2029任务+20%"]
r014=p.index.get_loc("R014")
gross,net,_=inputs(base)
subcaps=cfg["单台补贴上限"]
fiscal_gap=summary.at["任务量+20%","期末缺口"]
locked_gap=summary.at["2029任务+20%","期末缺口"]
proof=baseline[["新增台数","在役台数","投放站数","累计充电桩","覆盖单/日","覆盖率%","设备净支出","新增配套","运维","电费","年度支出"]]
scene_view=scene_stats[scene_stats["情景"]==base.name].pivot(index="场景",columns="年度",values="覆盖率%")
base_demand=inputs(base)[2]
base_ceiling=ceilings(base_demand,None,2)
reachability=[]
for c in pd.unique(scene):
    idx=scene==c
    ds=base_demand[0,idx].sum(); upper=base_ceiling[0,idx].sum()
    reachability.append([c,ds,upper,100*upper/ds,100*min(cfg["场景覆盖率下限"],upper/ds),
                         max(0,cfg["场景覆盖率下限"]*ds-upper)])
reachability=pd.DataFrame(reachability,columns=["场景","任务量","物理上界","物理上界%","有效考核线%","距85%不可达缺口"]).set_index("场景")
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>问题四｜灵敏度分析与滚动采购</title><style>
*{{box-sizing:border-box}}body{{max-width:1180px;margin:auto;padding:32px 28px 64px;color:#203a40;font:16px/1.75 system-ui,sans-serif}}h1{{font-size:32px;line-height:1.3}}
h2{{margin:34px 0 10px;border-bottom:2px solid #356f72;font-size:22px}}h3{{font-size:18px}}p,li{{max-width:95ch}}li{{margin-bottom:8px}}
.scroll{{overflow:auto;margin:12px 0 22px}}table{{border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}}
td,th{{padding:5px 9px;border-bottom:1px solid #dce5e4;text-align:right}}thead{{background:#e8f1f0}}tbody th{{text-align:left}}
img{{max-width:100%;height:auto}}summary{{cursor:pointer;font-weight:650}}small{{color:#51676a}}
</style><main><h1>问题四｜灵敏度分析与滚动采购</h1>
<p>基准情景下，近期两年采购 {int(first.sum())} 台和 {int(baseline.loc[2028,'新增台数'])} 台，远期再购 {int(baseline.loc[2029,'新增台数'])} 台，期末覆盖 {baseline.loc[2029,'覆盖单/日']:,.0f} 单/日。年度覆盖率不是预设路径，而是在预算内权衡财政寿命成本、可替代人工成本和高危任务优先后得到。</p>
<h2>近期两年与远期一年怎样投放</h2>{table(proof)}<p>本表金额均为万元。班次、站点台数上限、可核验的产品门槛与第三问一致。预算每年按 4,000 万元、设备净采购上限 3,400 万元核对，不依赖结转。选型范围涵盖全部 48 款，其中 {int(eligible.any(axis=0).sum())} 款有可匹配站点。</p>
<ul><li><b>2027 年</b>购置 {buy2027}。R4/R5任务在目标函数中按1.25倍收益计权，因而在成本相近时优先。</li>
<li><b>2028 年</b>核对已到货机型、站点实绩和报价后，将 2027 年实际购置量锁定，重算剩余两年。基准预测下的新增为 {change_sites(base.name,2028)}。</li>
<li><b>2029 年</b>只调整新增部分。若任务量与基准一致，新增为 {change_sites(base.name,2029)}。三年的逐站在役量、配桩和缺口均见 CSV。</li></ul>
<details><summary>展开七类场景逐年覆盖率（%）</summary>{table(scene_view)}</details>
<h3>可达覆盖率与有效考核线</h3>{table(reachability)}
<p>附件把85%场景覆盖率列为软约束，本文逐年报告各场景覆盖率及距85%的差额，不把它改写为人为硬门槛。R4/R5站的任务收益权重提高25%，使其在相同成本下优先进入采购计划。</p>
<h2>四类因素对预算与部署的影响</h2>
<p>下表假定情景在 2027 年决策时已知，分别重排全部三年的采购。单价扰动对各年报价统一生效，技术系数在报价上连乘；任务量按每个站点同比例变化。无技术降价固定系数为 1，补贴维持 30% 仍受单台 {subcaps:.0f} 万元上限。其余参数一次只改变表中指定的因素。“价格补贴均冻结”同时冻结技术系数和补贴率。缺口单位为单/日。</p>
{table(summary.loc[[base.name,*scenario_names],view])}
<img src="data:image/png;base64,{chart}" alt="不同预知情景下三年支出与基准的差值，单位万元">
<p>单价上浮与下浮造成的支出变化并不对称，因为高价产品的补贴会触及单台上限。取消技术降价时，采购提前至 {summary.at['无技术降价','逐年新增']} 台。以主力 R014 为例，基准下三年每台补贴后净价为 {net[0,r014]:.2f}、{net[1,r014]:.2f}、{net[2,r014]:.2f} 万元；从 2028 到 2029，补贴退坡足以抵消技术降价。决策还要计入当年是否需要该台产能和资金的时间价值。</p>
<p>任务量整体增加20%时，提前规划方案需 {summary.at['任务量+20%','期末台数']} 台，期末覆盖率为 {summary.at['任务量+20%','期末覆盖率%']:.2f}%；任务下降20%时需 {summary.at['任务量−20%','期末台数']} 台，覆盖率为 {summary.at['任务量−20%','期末覆盖率%']:.2f}%。覆盖率随任务结构和成本收益共同变化，并非固定验收值。</p>
<h2>2029 年预测变动后的处理</h2>
<p>锁定基准方案的 2027、2028 年实际批次，共 {baseline.loc[2028,'在役台数']} 台，假设设备继续留在原站运行。若 2029 年全市各站任务量降至基准的 80% 或上升至 120%，只重算最后一年。对照列另按原清单照常购买，直接用新需求检验覆盖率。</p>
{table(summary.loc[branch_names,view].join(fixed['照原清单覆盖率%']))}
<p>锁定前两年采购后，2029年任务下降或上升20%时，本次成本收益模型均不建议追加设备，而是由既有设备吸收可承接任务。需求上升情景的期末覆盖率降至 {summary.at['2029任务+20%','期末覆盖率%']:.2f}%，说明应在实际服务价值高于当前人工成本口径时重新校准收益参数，而不是机械追求固定覆盖率。</p>
<h2>与第三问和赛事政策的衔接</h2>
<p>基准滚动方案三年财政支出 {baseline['年度支出'].sum():,.2f} 万元，各批设备六年寿命成本折算到2027年初为 {summary.at[base.name,'寿命成本现值']:,.2f} 万元。人工成本替代额按本站实际覆盖比例和年度上涨系数估算，仅作为社会收益上界；未实际撤减或转用的岗位不计财政节约。</p>
<ol>
<li><b>按站点复核硬约束。</b>签约前对机型、自由度、续航、定位精度、智能泛化、适配、安全及 TRL 逐项实测，达标后再锁定逐站型号；最低负载按同站在役机器人总额定负载核验。</li>
<li><b>为增长敏感站点预留选型余地。</b>任务量全期增长20%时模型配置 {summary.at['任务量+20%','期末台数']} 台；若到2029年才确认增长，锁定前两年计划后的期末覆盖率为 {summary.at['2029任务+20%','期末覆盖率%']:.2f}%。应在合同中保留扩容批次和交货周期条款。</li>
<li><b>以补贴后净价安排采购批次。</b>对每个报价逐台计算技术降价与 25 万元补贴上限，财政部门在年度下单前核对补贴资格和额度。R014 的 2028 年净价低于 2029 年，对确定需要的批次应结合服务收益比价。</li>
<li><b>把远期批量设为可调整数量。</b>基准模型在2027年完成经济上值得实施的采购，随后两年根据实际任务、报价和补贴重新求解；本次基准数据下2028、2029均无需追加，不代表合同中应取消滚动复核。</li>
<li><b>把高危任务和安全核验列入采购验收。</b>高危站用实际交付单量作考核，R5 核对防爆证书，R4 核查现场可燃气体条件、功能安全和失联停机措施。维修、停机或认证缺失时保留人工接管。</li>
<li><b>年度预算同时列设备、运维和配套。</b>基准 2029 年设备净采购 {baseline.loc[2029,'设备净支出']:.2f} 万元，同年运维已达 {baseline.loc[2029,'运维']:.2f} 万元。按批次追踪质保到期、运维涨幅、充电桩和站点改造，避免只以设备报价核算专项支出。</li>
<li><b>用实际替岗收益选择实施速度。</b>逐站核实岗位是否真正撤减或转岗，并用实际人工、等待和服务价值更新目标函数；未形成的替岗不计财政节约。</li></ol>
<h2>复算口径</h2>
<p>以站点、型号、采购年为索引设置新增整数变量，在役量为历年新增累计，不提前报废或跨站调拨。站点一旦投放，要求同站在役机器人的总额定负载满足 ΣⱼLⱼxᵢⱼ≥Lᵢmin；交付量取站点需求与有效产能的较小值。覆盖率是优化结果，不预先规定年度档位。</p>
<p>模型最小化“六年财政寿命成本现值－三年可替代人工成本现值”，R4/R5站的人工替代收益乘1.25体现高危优先。第t年净价＝报价×价格扰动×技术系数－min(补贴率×报价,25)；运维年增3%，质保内减免50%，残值率10%，折现率5%。任一年度设备净购置不超额度的85%，首年运维不超900万元，三年总财政支出不超12000万元。</p>
<p><small>数据来自赛题 Excel 的产品库、站点需求、适配矩阵、危险约束及政策参数。使用 OpenAI Codex（GPT-6 系列，2026-11-27，具体版本发布日期未提供）辅助数据复算。分析假设、逐站结果和程序一并提供。</small></p></main></html>"""
(out/"问题四分析.html").write_text(html,encoding="utf-8")
