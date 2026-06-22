# -*- coding: utf-8 -*-
"""
backtest.py —— 第 3 步：回测每个因子到底有没有用

这一步是整个项目的「含金量」所在。对每个因子，我们做这些事：

(A) 月度调仓 + 分位数组合：
    每个月底，把所有股票按「因子分」从低到高排序，平均切成 5 组(Q1..Q5)。
    Q5 = 因子分最高的一组(我们最看好)，Q1 = 最低的一组。
    每组【等权重】买入，持有一个月，下月再按新分数重排。

(B) 多空组合(long-short)：
    做多 Q5、做空 Q1。它的收益 = Q5收益 - Q1收益。
    好处：把「大盘整体涨跌」对冲掉，剩下的就是「因子本身的选股能力」。

(C) 避免未来函数：
    用「第 t 月底的因子」去赚「t→t+1 月的收益」(fwd_ret)。严格不偷看未来。

(D) 扣交易成本：
    每月换仓会买卖股票，产生手续费。我们估算每组的「换手率」，
    按【单边 0.05%】费率扣费。毛收益(gross)和净收益(net)都报。

(E) IC 分析(信息系数 Information Coefficient)：
    每个月，算「因子分」和「下期收益」的【斯皮尔曼秩相关系数】。
    通俗说：因子排名和实际涨跌排名，吻不吻合？
      IC 为正且越大 = 因子越能预测谁涨谁跌；IC≈0 = 没预测力。
    报告：平均 IC、IC 的 t 值、IR(=IC均值/IC标准差，类似「稳定性」)。

(F) 还做一个「等权合成因子」：把 5 个因子各自标准化后简单相加，看组合效果。

最后对每个因子输出：多空净值曲线图、年化收益、夏普、最大回撤、平均IC、换手率，
并打印一张总表 + 存 CSV + 存图到 output/。
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")  # 不弹窗，直接存图
import matplotlib.pyplot as plt

# 解决 macOS 上中文显示成方框：用系统自带中文字体
for font in ["Hiragino Sans GB", "Arial Unicode MS", "PingFang SC", "STHeiti"]:
    try:
        matplotlib.font_manager.findfont(font, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [font]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False  # 负号正常显示

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "output")
os.makedirs(OUT_DIR, exist_ok=True)

FACTOR_COLS = ["momentum", "lowvol", "size", "value", "reversal"]
FACTOR_CN = {
    "momentum": "动量",
    "lowvol": "低波动",
    "size": "规模(小盘)",
    "value": "价值(低PB)",
    "reversal": "短期反转",
    "combo": "等权合成",
}

N_QUANTILES = 5          # 分 5 组
COST_PER_SIDE = 0.0005   # 单边交易成本 0.05%
ANN = 12                 # 月度 -> 年化的换算因子（一年 12 个月）


# ----------------------------------------------------------------------
# 工具函数
# ----------------------------------------------------------------------
def zscore(s):
    """横截面标准化：(x-均值)/标准差。用于合成因子。"""
    mu, sd = s.mean(), s.std()
    if sd == 0 or np.isnan(sd):
        return s * 0.0
    return (s - mu) / sd


def perf_stats(monthly_ret):
    """
    给一条「月收益序列」，算：年化收益、年化波动、夏普、最大回撤、累计净值终值。
    夏普这里用「无风险利率=0」的简化口径（作品集常见做法，已在README说明）。
    """
    r = monthly_ret.dropna()
    if len(r) < 6:
        return dict(ann_ret=np.nan, ann_vol=np.nan, sharpe=np.nan,
                    mdd=np.nan, final_nav=np.nan, n=len(r))
    nav = (1 + r).cumprod()
    ann_ret = nav.iloc[-1] ** (ANN / len(r)) - 1     # 几何年化
    ann_vol = r.std() * np.sqrt(ANN)
    sharpe = (r.mean() * ANN) / ann_vol if ann_vol > 0 else np.nan
    roll_max = nav.cummax()
    mdd = (nav / roll_max - 1).min()                 # 最大回撤(负数)
    return dict(ann_ret=ann_ret, ann_vol=ann_vol, sharpe=sharpe,
                mdd=mdd, final_nav=nav.iloc[-1], n=len(r))


# ----------------------------------------------------------------------
# 单因子回测
# ----------------------------------------------------------------------
def backtest_one_factor(df, factor):
    """
    对单个因子做完整回测。
    df 必须含列：ym(月份), code, fwd_ret(下期收益), 以及该 factor 列。
    返回：
      ls_gross, ls_net : 多空组合的月度毛/净收益序列(index=月份)
      q_navs           : 各分位数组合的累计净值(DataFrame)
      ic_series        : 每月 IC 序列
      info             : 一堆统计量的 dict
    """
    months = sorted(df["ym"].unique())

    # 记录每月、每个分位的等权收益（毛）；以及每月多空换手率
    q_gross = {q: [] for q in range(1, N_QUANTILES + 1)}
    q_net = {q: [] for q in range(1, N_QUANTILES + 1)}
    ls_gross_list, ls_net_list = [], []
    ic_list = []
    ret_index = []

    prev_weights = {q: None for q in range(1, N_QUANTILES + 1)}  # 上月各组持仓(等权名单)
    turnovers = []

    for m in months:
        sub = df[df["ym"] == m].copy()
        # 该月：因子有值、下期收益有值，才能用
        sub = sub.dropna(subset=[factor, "fwd_ret"])
        if len(sub) < N_QUANTILES * 3:   # 票太少，分不出5组，跳过这个月
            continue

        # ---- IC：因子分 vs 下期收益 的斯皮尔曼秩相关 ----
        ic, _ = stats.spearmanr(sub[factor], sub["fwd_ret"])
        ic_list.append(ic)

        # ---- 分 5 组（按因子分从低到高）----
        # 用 rank 再切，避免重复值导致 qcut 报错
        ranks = sub[factor].rank(method="first")
        try:
            sub["q"] = pd.qcut(ranks, N_QUANTILES, labels=range(1, N_QUANTILES + 1))
        except ValueError:
            continue
        sub["q"] = sub["q"].astype(int)

        ret_index.append(m)
        m_turnover = []
        for q in range(1, N_QUANTILES + 1):
            grp = sub[sub["q"] == q]
            names = set(grp["code"])
            # 等权：每只权重 = 1/票数
            w = 1.0 / len(names) if len(names) > 0 else 0.0
            gross_ret = grp["fwd_ret"].mean()  # 等权 = 平均
            q_gross[q].append(gross_ret)

            # 换手率：和上月持仓比，权重变化绝对值之和 / 2（单边换手）
            if prev_weights[q] is None:
                turn = 1.0  # 建仓首月，全买入
            else:
                old = prev_weights[q]
                all_names = names | old.keys() if isinstance(old, dict) else names | set(old)
                # 统一成等权权重字典
                new_w = {c: w for c in names}
                old_w = old
                turn = 0.5 * sum(abs(new_w.get(c, 0) - old_w.get(c, 0)) for c in all_names)
            # 扣成本：净收益 = 毛收益 - 换手率 × 单边费率 ×2(买卖各一次)
            net_ret = gross_ret - turn * COST_PER_SIDE * 2
            q_net[q].append(net_ret)
            m_turnover.append(turn)
            prev_weights[q] = {c: w for c in names}

        # ---- 多空：Q5 - Q1 ----
        ls_g = q_gross[N_QUANTILES][-1] - q_gross[1][-1]
        ls_n = q_net[N_QUANTILES][-1] - q_net[1][-1]
        ls_gross_list.append(ls_g)
        ls_net_list.append(ls_n)
        # 多空换手率 ~ Q5 和 Q1 两条腿的平均
        turnovers.append(np.mean([m_turnover[N_QUANTILES - 1], m_turnover[0]]))

    idx = pd.PeriodIndex(ret_index, freq="M")
    ls_gross = pd.Series(ls_gross_list, index=idx)
    ls_net = pd.Series(ls_net_list, index=idx)

    # 各分位净值
    q_navs = {}
    for q in range(1, N_QUANTILES + 1):
        s = pd.Series(q_gross[q], index=idx)
        q_navs[q] = (1 + s).cumprod()
    q_navs = pd.DataFrame(q_navs)

    ic_series = pd.Series(ic_list, index=idx[:len(ic_list)] if len(ic_list) == len(idx) else None)
    ic_arr = np.array(ic_list, dtype=float)
    ic_arr = ic_arr[~np.isnan(ic_arr)]

    # IC 统计：均值、t值、IR
    ic_mean = ic_arr.mean() if len(ic_arr) else np.nan
    ic_std = ic_arr.std(ddof=1) if len(ic_arr) > 1 else np.nan
    ic_ir = ic_mean / ic_std if (ic_std and ic_std > 0) else np.nan
    ic_t = ic_mean / (ic_std / np.sqrt(len(ic_arr))) if (ic_std and ic_std > 0) else np.nan

    g = perf_stats(ls_gross)
    n = perf_stats(ls_net)
    info = dict(
        factor=factor,
        n_months=len(idx),
        avg_turnover=float(np.mean(turnovers)) if turnovers else np.nan,
        ic_mean=ic_mean, ic_t=ic_t, ic_ir=ic_ir,
        ls_gross_ann=g["ann_ret"], ls_gross_sharpe=g["sharpe"],
        ls_net_ann=n["ann_ret"], ls_net_sharpe=n["sharpe"],
        ls_net_mdd=n["mdd"], ls_net_finalnav=n["final_nav"],
    )
    return ls_gross, ls_net, q_navs, pd.Series(ic_list, index=idx), info


def add_combo_factor(df):
    """加一个「等权合成因子」列：每月把5个因子各自横截面z-score后相加。"""
    df = df.copy()
    parts = []
    for f in FACTOR_COLS:
        z = df.groupby("ym")[f].transform(zscore)
        parts.append(z)
    df["combo"] = pd.concat(parts, axis=1).mean(axis=1)  # 平均=等权相加再/5
    return df


# ----------------------------------------------------------------------
# 画图
# ----------------------------------------------------------------------
def plot_quantiles(factor, q_navs, is_sample):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for q in q_navs.columns:
        ax.plot(q_navs.index.to_timestamp(), q_navs[q].values,
                label=f"Q{q}" + ("(最高分)" if q == N_QUANTILES else ("(最低分)" if q == 1 else "")))
    title = f"{FACTOR_CN.get(factor, factor)} 因子：5 个分位组合的累计净值(毛收益)"
    if is_sample:
        title += "  [合成示例数据]"
    ax.set_title(title)
    ax.set_xlabel("时间")
    ax.set_ylabel("累计净值(起点=1)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT_DIR, f"quantiles_{factor}.png")
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


def plot_longshort(all_ls_net, is_sample):
    """把所有因子的多空净值曲线画在一张图里对比。"""
    fig, ax = plt.subplots(figsize=(9, 5))
    for factor, s in all_ls_net.items():
        nav = (1 + s).cumprod()
        ax.plot(nav.index.to_timestamp(), nav.values,
                label=f"{FACTOR_CN.get(factor, factor)}")
    ax.axhline(1.0, color="gray", lw=0.8, ls="--")
    title = "各因子「多空组合」累计净值(已扣交易成本)"
    if is_sample:
        title += "  [合成示例数据]"
    ax.set_title(title)
    ax.set_xlabel("时间")
    ax.set_ylabel("累计净值(起点=1)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT_DIR, "longshort_all.png")
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


def plot_ic_bar(summary_df, is_sample):
    """把各因子的平均 IC 画成柱状图。"""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = [FACTOR_CN.get(f, f) for f in summary_df["factor"]]
    vals = summary_df["ic_mean"].values
    colors = ["#2e7d32" if v > 0 else "#c62828" for v in vals]
    ax.bar(names, vals, color=colors)
    ax.axhline(0, color="black", lw=0.8)
    title = "各因子平均 IC(信息系数)：正=有正向预测力"
    if is_sample:
        title += "  [合成示例数据]"
    ax.set_title(title)
    ax.set_ylabel("平均 IC")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = os.path.join(OUT_DIR, "ic_bar.png")
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def main():
    print("=" * 56)
    print(" 第3步 backtest.py：回测 + IC + 扣成本 + 画图")
    print("=" * 56)

    path = os.path.join(DATA_DIR, "factors_monthly.csv")
    if not os.path.exists(path):
        raise FileNotFoundError("找不到 factors_monthly.csv，请先跑 compute_factors.py")
    df = pd.read_csv(path)
    df["ym"] = pd.PeriodIndex(df["ym"], freq="M")

    is_sample = os.path.exists(os.path.join(DATA_DIR, "sample_prices_monthly.csv")) and \
        not os.path.exists(os.path.join(DATA_DIR, "prices_monthly.csv"))

    df = add_combo_factor(df)
    factors = FACTOR_COLS + ["combo"]

    summaries = []
    all_ls_net = {}
    for f in factors:
        ls_g, ls_n, q_navs, ic_s, info = backtest_one_factor(df, f)
        summaries.append(info)
        all_ls_net[f] = ls_n
        pq = plot_quantiles(f, q_navs, is_sample)
        print(f"[图] {pq}")

    summary_df = pd.DataFrame(summaries)

    # 存净值序列(给README/复现用)
    nav_out = pd.DataFrame({FACTOR_CN.get(f, f): (1 + all_ls_net[f]).cumprod()
                            for f in factors})
    nav_out.index = nav_out.index.to_timestamp()
    nav_out.to_csv(os.path.join(OUT_DIR, "longshort_nav.csv"), encoding="utf-8-sig")

    p1 = plot_longshort(all_ls_net, is_sample)
    p2 = plot_ic_bar(summary_df, is_sample)
    print(f"[图] {p1}")
    print(f"[图] {p2}")

    # 整理汇总表，存 CSV + 漂亮打印
    show = summary_df.copy()
    show["因子"] = show["factor"].map(lambda x: FACTOR_CN.get(x, x))
    cols_order = ["因子", "n_months", "ic_mean", "ic_t", "ic_ir",
                  "ls_gross_ann", "ls_gross_sharpe",
                  "ls_net_ann", "ls_net_sharpe", "ls_net_mdd", "avg_turnover"]
    show = show[cols_order]
    show.columns = ["因子", "月数", "平均IC", "IC_t值", "IC_IR",
                    "多空年化(毛)", "夏普(毛)", "多空年化(净)", "夏普(净)",
                    "最大回撤(净)", "月均换手"]
    summary_path = os.path.join(OUT_DIR, "factor_summary.csv")
    show.to_csv(summary_path, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    print("\n================= 因子回测汇总表 =================")
    print(show.to_string(index=False))
    print("=" * 50)
    print(f"[存盘] 汇总表 -> {summary_path}")
    if is_sample:
        print("\n** 当前使用【合成示例数据】，以上数字仅演示流程，不是真实结论! **")
    print("\n第3步完成。全部结果在 output/ 文件夹。\n")


if __name__ == "__main__":
    main()
