# -*- coding: utf-8 -*-
"""
compute_factors.py —— 第 2 步：把价格/财务原料，加工成「因子」

什么是「因子」？
  因子 = 一个能给股票打分、并且我们【猜】它和未来涨跌有关的数值。
  比如「过去一年涨得多的股票，下个月是不是更可能继续涨？」——这就是「动量因子」。
  我们给每只股票算一个动量分，分高的排前面。到底有没有用，第 3 步回测见分晓。

本脚本算 5 个因子（每个月、对所有股票横向打分）：
  1) 动量 momentum    = 过去 12 个月收益，但【剔除最近 1 个月】(经典做法，避开短期反转)
  2) 低波动 lowvol    = 过去 12 个月「月收益波动率」取负号(波动越小，因子分越高)
  3) 规模 size        = -log(流通市值)   (小市值股票分高，对应「小盘效应」)
  4) 价值 value       = 1 / PB           (市净率越低=越便宜，因子分越高)
  5) 短期反转 reversal= -上个月收益       (上月跌得多的，赌它下月反弹)

关键纪律：避免「未来函数」(look-ahead bias)
  - 在第 t 个月底给股票打分时，【只能用 ≤ t 月底就已知的数据】。
  - 上面 5 个因子，全部只用「截至 t 月底的历史价格 / 当时的 PB」，没有用到未来。
  - 第 3 步回测时，会用「t 月底的因子」去预测「t→t+1 月的收益」，时间上严格不偷看。

输入：data/prices_monthly.csv 和 data/prices_daily.csv（真实），
      或 data/sample_prices_monthly.csv（合成示例）。
输出：data/factors_monthly.csv —— 一张长表，每行是 (月份, 股票, 各因子原始值, 下期收益)。
"""

import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

# 这些是「方向已经调好」的因子：分数越高 = 我们越看好。后面回测直接用。
FACTOR_COLS = ["momentum", "lowvol", "size", "value", "reversal"]


def load_monthly():
    """优先读真实月度数据；没有就读合成示例。返回 (df, is_sample)。"""
    real = os.path.join(DATA_DIR, "prices_monthly.csv")
    samp = os.path.join(DATA_DIR, "sample_prices_monthly.csv")
    if os.path.exists(real):
        df = pd.read_csv(real, parse_dates=["date"])
        print(f"[读取] 真实月度数据 {real}  ({len(df):,} 行)")
        return df, False
    elif os.path.exists(samp):
        df = pd.read_csv(samp, parse_dates=["date"])
        print(f"[读取] 合成示例数据 {samp}  ({len(df):,} 行)")
        return df, True
    else:
        raise FileNotFoundError("找不到月度数据，请先运行 fetch_data.py")


def compute_factors(df):
    """
    输入月末长表（含 close, pbMRQ, float_mktcap），输出加上各因子列 + 下期收益列。
    所有计算按「每只股票时间序列」做，绝不跨股票借未来。
    """
    df = df.sort_values(["code", "date"]).reset_index(drop=True)

    # 用「年-月」周期当月份标签，方便对齐
    df["ym"] = df["date"].dt.to_period("M")

    g = df.groupby("code", group_keys=False)

    # 本月收益 = 本月收盘 / 上月收盘 - 1
    df["ret_1m"] = g["close"].apply(lambda s: s.pct_change())

    # 下期收益 = 下个月的 ret_1m（把未来一格收益“拉”到当前行，回测时用它当“答案”）
    df["fwd_ret"] = g["ret_1m"].shift(-1)

    # --- 因子 1：动量（过去12月，剔除最近1月）---
    # 做法：累计收益(t-12 -> t-1)。等价于 close(t-1)/close(t-13) - 1。
    def momentum(s):
        c = s
        return (c.shift(1) / c.shift(13)) - 1.0
    df["momentum"] = g["close"].apply(momentum)

    # --- 因子 2：低波动（过去12个月「月收益」的标准差，取负）---
    def lowvol(s):
        # s 是某只股票的 ret_1m 序列；rolling 12 个月的 std，再取负
        return -s.rolling(window=12, min_periods=10).std()
    df["lowvol"] = g["ret_1m"].apply(lowvol)

    # --- 因子 3：规模（-log 流通市值，小盘分高）---
    df["size"] = -np.log(df["float_mktcap"].where(df["float_mktcap"] > 0))

    # --- 因子 4：价值（1/PB，便宜分高）---
    pb = df["pbMRQ"].where(df["pbMRQ"] > 0)
    df["value"] = 1.0 / pb

    # --- 因子 5：短期反转（-上月收益）---
    df["reversal"] = -df["ret_1m"]

    return df


def main():
    print("=" * 56)
    print(" 第2步 compute_factors.py：计算因子")
    print("=" * 56)
    df, is_sample = load_monthly()
    df = compute_factors(df)

    out = df[["date", "ym", "code", "name", "close",
              "ret_1m", "fwd_ret"] + FACTOR_COLS].copy()
    path = os.path.join(DATA_DIR, "factors_monthly.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")

    # 打印一点「健康检查」信息，方便核对（不是编的，是真实统计）
    n_months = out["ym"].nunique()
    n_codes = out["code"].nunique()
    print(f"[存盘] 因子长表 -> {path}")
    print(f"       共 {n_months} 个月, {n_codes} 只股票, {len(out):,} 行")
    print("       各因子非空数量(看数据完整度):")
    for c in FACTOR_COLS:
        print(f"         {c:10s}: {out[c].notna().sum():>7,} 个有效值")
    if is_sample:
        print("       ** 提醒：当前用的是【合成示例数据】，结果仅演示流程! **")
    print("第2步完成。\n")


if __name__ == "__main__":
    main()
