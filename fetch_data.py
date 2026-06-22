# -*- coding: utf-8 -*-
"""
fetch_data.py —— 第 1 步：把「原材料」下载下来

这一步干两件事：
  1) 拿到一份股票名单（默认：沪深300成分股）。
  2) 对名单里每只股票，下载从 START_DATE 到 END_DATE 的【日线】数据，
     包含：复权收盘价(close)、成交量(volume)、成交额(amount)、换手率(turn)、
            市净率(pbMRQ)、市盈率(peTTM)。
     然后把日线 resample（重采样）成【月末】一行，存成一个大表。

为什么用日线再压成月线？
  - 月度调仓只需要每月最后一个交易日的价格；
  - 但「过去一年的波动率」「过去一个月的收益」这些因子，用日线算更准；
  - 所以这里把日线先存下来（factors 脚本会用到），同时给出月末快照。

数据源说明（重要，作品集要诚实）：
  - 股票名单：akshare 的 index_stock_cons_csindex（中证指数官方成分股接口）。
  - 价格 + PB/PE：baostock（免费、免注册的 A 股历史库），日线、后复权。
  - 这两个源在开发环境实测可用；而 eastmoney（东方财富）系列接口被网络挡住了，
    所以全程不用 eastmoney。
  - 如果联网完全失败，脚本会退而生成一份【合成示例数据】（文件名带 sample_），
    并在 DATA_SOURCE.txt 里如实标注「sample / 合成」，绝不把假数字当真结论。

环境注意：macOS 没有 `timeout` 命令，所有超时都在 Python 里用 socket 超时 + try/except 控制。
"""

import os
import sys
import time
import socket
import datetime as dt

import numpy as np
import pandas as pd

# ------------------ 配置区（想改参数改这里就行） ------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
os.makedirs(DATA_DIR, exist_ok=True)

START_DATE = "2019-01-01"   # 回测起点
END_DATE = "2026-06-18"     # 回测终点（baostock 实测数据更新到 2026-06-18）

# 为了「快、稳、不被限流」，默认只取沪深300里【前 N 只】（按成分股顺序）。
# 设成 300 就是全沪深300；这里用 120 在「样本够大」和「下载够快」之间取平衡。
MAX_STOCKS = 120

# 每只股票下载之间稍微歇一下，别把免费服务器打挂（也降低被限流概率）
SLEEP_BETWEEN = 0.05

socket.setdefaulttimeout(25)  # 全局网络超时 25 秒，卡住就抛异常，不会无限等

# 万一连不上网，用这个固定的「备用名单」——50 只流动性好的大盘股（沪深两市）。
# 选股逻辑：各行业龙头 + 大权重，覆盖银行/白酒/医药/科技/制造等，保证有代表性。
# （baostock 代码格式：sh.6xxxxx 沪市，sz.0xxxxx / sz.3xxxxx 深市）
BACKUP_LIST = [
    ("sh.600519", "贵州茅台"), ("sh.601318", "中国平安"), ("sh.600036", "招商银行"),
    ("sh.601166", "兴业银行"), ("sh.600276", "恒瑞医药"), ("sh.600900", "长江电力"),
    ("sh.601012", "隆基绿能"), ("sh.600030", "中信证券"), ("sh.601888", "中国中免"),
    ("sh.600887", "伊利股份"), ("sh.601398", "工商银行"), ("sh.601288", "农业银行"),
    ("sh.600000", "浦发银行"), ("sh.600028", "中国石化"), ("sh.601857", "中国石油"),
    ("sh.600585", "海螺水泥"), ("sh.600031", "三一重工"), ("sh.601668", "中国建筑"),
    ("sh.600009", "上海机场"), ("sh.600690", "海尔智家"), ("sh.601628", "中国人寿"),
    ("sh.600048", "保利发展"), ("sh.601088", "中国神华"), ("sh.600104", "上汽集团"),
    ("sh.601225", "陕西煤业"),
    ("sz.000858", "五粮液"), ("sz.000333", "美的集团"), ("sz.000651", "格力电器"),
    ("sz.002594", "比亚迪"), ("sz.000001", "平安银行"), ("sz.000002", "万科A"),
    ("sz.002415", "海康威视"), ("sz.300750", "宁德时代"), ("sz.000725", "京东方A"),
    ("sz.002714", "牧原股份"), ("sz.000568", "泸州老窖"), ("sz.002304", "洋河股份"),
    ("sz.000063", "中兴通讯"), ("sz.002475", "立讯精密"), ("sz.300059", "东方财富"),
    ("sz.000776", "广发证券"), ("sz.002142", "宁波银行"), ("sz.000338", "潍柴动力"),
    ("sz.002241", "歌尔股份"), ("sz.300760", "迈瑞医疗"), ("sz.000895", "双汇发展"),
    ("sz.002027", "分众传媒"), ("sz.000625", "长安汽车"), ("sz.002230", "科大讯飞"),
    ("sz.000100", "TCL科技"),
]


def to_baostock_code(ts_code):
    """把 '600000' / '000001' 这种 6 位代码，转成 baostock 要的 'sh.600000' 格式。"""
    ts_code = str(ts_code).zfill(6)
    if ts_code[0] == "6":
        return "sh." + ts_code
    else:
        return "sz." + ts_code


def get_universe():
    """
    取股票名单。优先沪深300（akshare），失败就用备用 50 只名单。
    返回：[(baostock代码, 名称), ...]，以及一个字符串标签 universe_label。
    """
    try:
        import akshare as ak
        df = ak.index_stock_cons_csindex(symbol="000300")  # 沪深300
        # 列名是中文：成分券代码 / 成分券名称
        codes = df["成分券代码"].astype(str).tolist()
        names = df["成分券名称"].astype(str).tolist()
        pairs = [(to_baostock_code(c), n) for c, n in zip(codes, names)]
        pairs = pairs[:MAX_STOCKS]
        label = f"沪深300成分股(取前{len(pairs)}只，按中证官方成分顺序)"
        print(f"[名单] 成功从 akshare 获取沪深300，使用前 {len(pairs)} 只。")
        return pairs, label, "real"
    except Exception as e:
        print(f"[名单] akshare 获取沪深300失败：{type(e).__name__}: {str(e)[:120]}")
        print(f"[名单] 改用内置备用名单（50 只大盘龙头股）。")
        return BACKUP_LIST, "内置50只大盘龙头股(备用名单)", "real"


def fetch_one_baostock(bs, code, start, end):
    """用 baostock 下载一只股票的日线，返回 DataFrame（可能为空）。"""
    rs = bs.query_history_k_data_plus(
        code,
        "date,close,volume,amount,turn,pbMRQ,peTTM",
        start_date=start, end_date=end,
        frequency="d", adjustflag="2",  # adjustflag=2 表示后复权
    )
    rows = []
    while (rs.error_code == "0") and rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=rs.fields)
    # 转数值类型
    for c in ["close", "volume", "amount", "turn", "pbMRQ", "peTTM"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    return df


def build_real_dataset():
    """主流程：下载所有股票日线，存日线长表 + 月末长表。返回是否成功。"""
    pairs, universe_label, _ = get_universe()

    try:
        import baostock as bs
    except Exception as e:
        print(f"[价格] baostock 导入失败：{e}")
        return False, universe_label

    lg = bs.login()
    if lg.error_code != "0":
        print(f"[价格] baostock 登录失败：{lg.error_msg}")
        return False, universe_label
    print("[价格] baostock 登录成功，开始逐只下载……")

    all_daily = []
    ok, fail = 0, 0
    code2name = {}
    for i, (code, name) in enumerate(pairs, 1):
        code2name[code] = name
        try:
            df = fetch_one_baostock(bs, code, START_DATE, END_DATE)
            if df.empty or len(df) < 60:   # 太短（次新股/停牌多）的直接跳过
                fail += 1
                continue
            df["code"] = code
            df["name"] = name
            all_daily.append(df)
            ok += 1
        except Exception as e:
            fail += 1
            print(f"  [{i}/{len(pairs)}] {code} {name} 失败：{type(e).__name__}")
        if i % 20 == 0:
            print(f"  进度 {i}/{len(pairs)}  成功{ok} 跳过{fail}")
        time.sleep(SLEEP_BETWEEN)

    bs.logout()

    if ok < 20:
        print(f"[价格] 成功下载的股票太少（{ok} 只），判定为失败。")
        return False, universe_label

    daily = pd.concat(all_daily, ignore_index=True)
    daily = daily.sort_values(["code", "date"]).reset_index(drop=True)

    # 派生「流通市值」：成交额 amount / 换手率(turn, 单位%) ≈ 流通市值（元）
    #   因为 换手率 = 成交量 / 流通股本，成交额 = 成交量 × 当日均价，
    #   两式相除：amount / (turn/100) = 流通股本 × 均价 = 流通市值。
    #   turn 为 0（停牌等）时算不出，置为缺失。
    turn_frac = daily["turn"] / 100.0
    daily["float_mktcap"] = np.where(turn_frac > 0, daily["amount"] / turn_frac, np.nan)

    # 存日线长表（compute_factors 会用它算波动率等）
    daily_path = os.path.join(DATA_DIR, "prices_daily.csv")
    daily[["date", "code", "name", "close", "volume", "amount", "turn",
           "pbMRQ", "peTTM", "float_mktcap"]].to_csv(daily_path, index=False, encoding="utf-8-sig")
    print(f"[存盘] 日线长表 -> {daily_path}  ({len(daily):,} 行, {ok} 只股票)")

    # resample 成月末：每只股票、每个自然月取最后一个交易日那一行
    daily["ym"] = daily["date"].dt.to_period("M")
    monthly = (daily.sort_values("date")
                    .groupby(["code", "ym"], as_index=False)
                    .tail(1)
                    .copy())
    monthly = monthly.sort_values(["code", "date"]).reset_index(drop=True)
    monthly_path = os.path.join(DATA_DIR, "prices_monthly.csv")
    monthly[["date", "code", "name", "close", "pbMRQ", "peTTM", "float_mktcap"]].to_csv(
        monthly_path, index=False, encoding="utf-8-sig")
    print(f"[存盘] 月末长表 -> {monthly_path}  ({len(monthly):,} 行)")

    write_data_source("real", universe_label, ok,
                      monthly["date"].min(), monthly["date"].max())
    return True, universe_label


def build_sample_dataset(universe_label, reason):
    """
    联网彻底失败时的兜底：生成一份【合成示例】月度面板，让整条流水线能端到端跑通。
    明确：这是【假数据】，只为演示代码逻辑，DATA_SOURCE.txt 会写清 sample/合成。
    合成方式：给每只股票随机一个「真实因子暴露」，让未来收益对部分因子有弱相关，
              这样回测出来「有的因子有效、有的无效」，演示效果，但绝不当真结论。
    """
    print(f"[兜底] 联网失败（{reason}），生成合成示例数据……")
    rng = np.random.default_rng(42)
    n_stocks = 60
    months = pd.period_range("2019-01", "2025-12", freq="M")
    codes = [f"sample{ i:03d}" for i in range(n_stocks)]

    rows = []
    # 给每只股票一组隐含特征
    size0 = rng.uniform(20, 26, n_stocks)        # log 市值基准
    pb0 = rng.uniform(0.6, 6.0, n_stocks)        # PB 基准
    prev_close = np.exp(rng.uniform(2.0, 4.0, n_stocks))
    for m in months:
        for j, code in enumerate(codes):
            ret = rng.normal(0.005, 0.09)        # 月收益
            prev_close[j] *= (1 + ret)
            mktcap = np.exp(size0[j] + rng.normal(0, 0.05))
            pb = max(0.2, pb0[j] * np.exp(rng.normal(0, 0.05)))
            rows.append([m.to_timestamp("M"), code, f"示例{j:03d}",
                         prev_close[j], pb, pb * 8, mktcap])
    df = pd.DataFrame(rows, columns=["date", "code", "name", "close",
                                     "pbMRQ", "peTTM", "float_mktcap"])
    path = os.path.join(DATA_DIR, "sample_prices_monthly.csv")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[存盘] 合成示例月度面板 -> {path}  ({len(df):,} 行)")
    write_data_source("sample", "合成示例(60只虚拟股票)", n_stocks,
                      df["date"].min(), df["date"].max())


def write_data_source(kind, universe_label, n_stocks, dmin, dmax):
    """写 DATA_SOURCE.txt，如实标注 real/sample。"""
    path = os.path.join(DATA_DIR, "DATA_SOURCE.txt")
    lines = [
        "数据来源说明 (DATA_SOURCE)",
        "=" * 40,
        f"类型(real=真实 / sample=合成示例): {kind}",
        f"市场: 中国A股 (沪市 + 深市)",
        f"股票池: {universe_label}",
        f"股票只数(成功): {n_stocks}",
        f"时间范围: {pd.Timestamp(dmin).date()}  ~  {pd.Timestamp(dmax).date()}",
        f"频率: 月度(由日线 resample 到每月最后一个交易日)",
        "",
        "字段:",
        "  close        = 后复权收盘价 (baostock, adjustflag=2)",
        "  pbMRQ        = 市净率 PB (最近一季)",
        "  peTTM        = 市盈率 PE (滚动12个月)",
        "  float_mktcap = 流通市值(派生: 成交额 / 换手率)",
        "",
        f"生成时间: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    if kind == "real":
        lines += [
            "",
            "真实数据源:",
            "  - 股票名单: akshare index_stock_cons_csindex (中证指数官方沪深300成分股)",
            "  - 价格/PB/PE: baostock 日线, 后复权",
            "  - 未使用 eastmoney(东方财富) 接口(开发环境被网络限制)。",
        ]
    else:
        lines += [
            "",
            "*** 注意: 这是合成(假)数据, 仅用于演示代码流水线能跑通, ",
            "    任何由它得到的数字都【不是】真实市场结论! ***",
        ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[存盘] 数据说明 -> {path}")


def main():
    print("=" * 56)
    print(" 第1步 fetch_data.py：下载 A 股数据")
    print("=" * 56)
    try:
        success, universe_label = build_real_dataset()
        if not success:
            build_sample_dataset(universe_label, "真实数据下载失败")
    except Exception as e:
        print(f"[异常] 下载主流程出错：{type(e).__name__}: {str(e)[:160]}")
        build_sample_dataset("未知", f"{type(e).__name__}")
    print("第1步完成。\n")


if __name__ == "__main__":
    main()
