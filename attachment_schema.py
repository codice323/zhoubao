# 本程序及代码是在AI工具辅助下完成的。
# AI工具名称:OpenAI Codex / Antigravity,版本/型号:Codex / Gemini（云端版本未公开）,开发机构/公司:OpenAI / Google,版本发布日期:未公开（使用日期:2026-11-27—2026-11-29）
# 说明：数学模型、约束定义与参数口径由参赛队独立设计与核验，AI 工具仅用于代码调试、断言检查与绘图辅助。
"""Read the corrected contest attachment and apply announced data rules."""

from pathlib import Path
import pandas as pd

SITE_FIELDS = {
    "站点编号": "站点", "场景类别": "场景", "站点名称": "名称", "所在区域": "区域",
    "经度\n(°E)": "经度", "纬度\n(°N)": "纬度", "站点面积\n(m²)": "面积",
    "日均任务量\n(单/日)": "任务量", "可替代人力\n(人)": "人力",
    "危险等级": "风险", "现有人工成本\n(万元/年)": "人工成本", "服务时段": "时段",
    "单站点采购\n台数上限": "台数上限", "最低负载\n(kg)": "最低负载",
    "最低自由度": "最低自由度", "最低续航\n(h)": "最低续航",
    "最高定位精度\n(mm)": "最大误差", "最低智能泛化分": "最低泛化",
    "适配分阈值": "最低适配", "可接受机型": "接受机型",
}


def default_book(root: Path) -> Path:
    """Return the default workbook path under the problem directory."""
    return next(root.glob("统一赛题*/附件.xlsx"))


def service_hours(window: str) -> float:
    """Compute service duration in hours from a window string."""
    if window == "24小时":
        return 24.0
    start, end = window.split("-")

    def minutes(t: str) -> int:
        h, m = map(int, t.split(":"))
        return 60 * h + m

    return ((minutes(end) - minutes(start)) % 1440) / 60.0


def shift_multiplier(window: str, threshold: float = 12) -> int:
    """Return 2 for double-shift windows (> threshold or 24h) and 1 otherwise."""
    return 2 if window == "24小时" or service_hours(window) > threshold else 1


def read_sites(book):
    frame = pd.read_excel(book, sheet_name="02-附件2站点需求", header=1)
    missing = set(SITE_FIELDS) - set(frame.columns)
    extra = set(frame.columns) - set(SITE_FIELDS)
    if missing or extra:
        raise ValueError(f"附件2字段不匹配：缺少 {sorted(missing)}；多出 {sorted(extra)}")
    frame = frame.rename(columns=SITE_FIELDS).set_index("站点")
    if not frame.index.is_unique or len(frame) != 36:
        raise ValueError("附件2站点编号不唯一或站点数不是36")
    frame["适配阈值原值"] = frame["最低适配"].astype(float)
    frame["最低适配"] = frame["适配阈值原值"] * 50
    if not frame["最低适配"].between(0, 100).all():
        raise ValueError("适配分阈值乘以50后超出0—100范围")
    return frame.sort_index()


def apply_product_corrections(frame, load_column="负载"):
    """Apply the organizer's correction: the unique 74.7 kg maximum is 200 kg."""
    matches = frame[load_column].eq(74.7)
    if matches.sum() != 1:
        raise ValueError(f"预期唯一一条74.7 kg记录，实际找到 {matches.sum()} 条")
    frame = frame.copy()
    frame.loc[matches, load_column] = 200.0
    return frame


def site_technical_eligibility(
    p, s, matrix, rules, ip_col="防护", err_col="定位误差", include_r4_chem=True
) -> pd.DataFrame:
    """Evaluate single-unit technical eligibility (excluding load) across all sites and products."""
    scores = matrix.loc[s.index, p.index]
    ip_dust = p[ip_col].str[2].astype(int)
    ip_water = p[ip_col].str[3].astype(int)
    eligible = pd.DataFrame(index=s.index, columns=p.index, dtype=bool)
    for sid, site in s.iterrows():
        risk = site["风险"]
        rule = rules.loc[risk]
        need_ip = rule["最低防护等级"]
        ok = (
            p["机型"].isin(site["接受机型"].split(";"))
            & (p["自由度"] >= site["最低自由度"])
            & (p["续航"] >= site["最低续航"])
            & (p[err_col] <= site["最大误差"])
            & (p["泛化"] >= site["最低泛化"])
            & (scores.loc[sid] >= site["最低适配"])
            & (ip_dust >= int(need_ip[2]))
            & (ip_water >= int(need_ip[3]))
            & (p["TRL"] >= rule["最低TRL"])
        )
        if rule["是否强制防爆认证"].startswith("是") or (
            include_r4_chem and risk == "R4" and "化工" in site["名称"]
        ):
            ok &= p["防爆"].eq("是")
        eligible.loc[sid] = ok
    return eligible


def validate_workbook(p, s, matrix, rules, cfg=None):
    """Run consistency assertions across all four attachment tables."""
    assert list(p.index) == [f"R{i:03}" for i in range(1, 49)]
    assert list(s.index) == [f"S{i:03}" for i in range(1, 37)]
    assert list(rules.index) == [f"R{i}" for i in range(1, 6)]
    assert p.notna().all().all() and s.notna().all().all() and rules.notna().all().all()
    assert s["风险"].isin(rules.index).all()
    assert all(set(t.split(";")) <= set(p["机型"]) for t in s["接受机型"])
    assert matrix.index.is_unique and set(matrix.index) == set(s.index)
    assert set(p.index) <= set(matrix.columns)
    scores = matrix.loc[s.index, p.index]
    assert scores.notna().all().all()
    assert ((scores == -1) | ((scores >= 0) & (scores <= 100))).all().all()
    assert (scores.ge(0).sum(axis=1) >= 3).all()
    om_col = "年运维" if "年运维" in p.columns else "运维"
    ratio = p[om_col] / p["单价"]
    assert ratio.between(0.08, 0.15).all()
    if cfg is not None:
        vals = cfg["取值"] if isinstance(cfg, pd.DataFrame) else cfg
        annual_sum = sum(float(vals[f"{y} 年度额度"]) for y in (2027, 2028, 2029))
        assert abs(annual_sum - float(vals["专项资金总额"])) < 1e-6
