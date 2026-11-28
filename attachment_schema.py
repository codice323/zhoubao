"""Read the corrected contest attachment and apply announced data rules."""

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
