"""案例 11：恒指创 20 日新高后，次日真的会继续涨吗？（2000—2026）

“创出新高，涨势会自己延续”是动量交易里最顺口的说法：收盘价刷出
20 个交易日新高，意味着买方刚刚赢下了过去一个月的拉锯，趋势理应有
惯性，次日接着涨。本案例检验这个说法。
数据：Yahoo Finance 日度收盘价，^HSI（恒生指数），2000 年 1 月 3 日—
2026 年 10 月 30 日共 6610 个交易日。所有收益均为对数收益。
时序定义（检验前固定，关键细节）：突破日 = 当日收盘价严格高于此前
20 个交易日的最高收盘价；破位日（安慰剂对照）= 当日收盘价严格低于
此前 20 个交易日的最低收盘价。需要 20 个交易日的历史窗口，因此检验
样本自 2000 年 1 月 31 日起，共 6590 天，其中有次日收益的为 6589 天
（最后一个交易日除外）。“次日”指下一个 ^HSI 交易日。
事前定义：
  突破日：收盘价 > 此前 20 个交易日最高收盘价（n=962，占样本 14.6%）；
  破位日：收盘价 < 此前 20 个交易日最低收盘价（n=744）。
  检验：次日收益对突破哑变量回归，Newey-West（5 阶滞后）标准误。
预注册杀死条件（原假设：突破日后次日恒指为正，且高于正常日子）：
  K1：突破日后次日恒指均值 <= 0，则原假设被否决；
  K2（安慰剂）：破位日后次日恒指同样为正，且幅度不小于突破日后涨幅
      的一半，则“次日上涨”不是突破特有的效应，原假设的表述被否决；
  K3（显著性门）：主检验 HAC |t| < 1.96，则原假设作为预测主张不成立。
原文结论（2026-10-30 报告快照，n=6589，突破日 962 天）：K1、K2 均未
触发，但 K3 触发——主检验 HAC 系数 +0.0704%，t=1.68，p=0.094，未达
常规显著水平，原假设作为预测主张不成立。突破日后次日均值 +0.0663%
（中位数 +0.0288%，上涨 52.0%），正常日子 -0.0084%；Welch t=1.79，
p=0.073。破位日后次日均值 +0.0240%（中位数 +0.0776%，上涨 52.0%）。
更关键的是去重之后：962 个突破日只属于 462 轮连续突破（最长一轮
11 天，233 轮只有孤零零的一天）；只取每轮第一天（独立起点，n=462），
次日均值 +0.0179%，中位数 -0.0108%，上涨 49.6%，5 日累计 -0.0201%；
HAC 系数 +0.0127%，t=0.26，p=0.79——所谓“新高之后继续涨”，很大程度
上是把同一段涨势重复数了好几遍数出来的。破位组去重后（387 个独立起
点）次日平均 -0.0638%，方向同样翻转。分层没有干净的剂量反应：突破
幅度 <0.5%（n=450）次日 +0.0405%；0.5% 至 1.5%（n=382）+0.0607%，
中位数 -0.0089%；>1.5%（n=130）+0.1720%，中位数 +0.1575%，上涨
58.5%。分时段方向翻转：2000—2007 年（n=331）+0.1042%；2008—2015 年
（n=267）+0.0477%；2016—2021 年（n=230）+0.0838%；2022—2026 年
（n=134）-0.0203%，中位数 -0.0895%，上涨 44.8%。破位组四时段分别
为 +0.0730%、-0.0660%、+0.0878%、+0.0348%。5 日累计：突破日后
+0.1421%，正常日子 -0.0220%，HAC 系数 +0.1328%，t=0.94，p=0.35；
去重后 5 日累计 -0.0201%。60 日新高对照：突破日 n=610，次日
+0.1184%，中位数 +0.0847%，上涨 54.6%，HAC 系数 +0.1263%，t=2.60，
p=0.009——全部计数下显著；但只取独立起点（n=277），次日 +0.0815%，
中位数 +0.0249%，上涨 51.6%，HAC 系数 +0.0810%，t=1.44，p=0.149，
不显著。破位组 60 日去重后次日 -0.1351%（n=191），与全部计数下的
+0.0914% 符号相反。最近两次触发：2026-08-21 收 26009.46 点，超出此前
20 日最高收盘价仅 0.0002%，次日跌 1.91%；2026-08-03 收 26009.40 点，
超出 0.48%，次日跌 0.60%。反例：2024-09-30 突破后次日涨 6.01%；
2024-10-07 突破后次日暴跌 9.88%，为样本里突破后最惨的一天。
注：之后重跑会延长样本，数字会小幅移动；docstring 中的数字以研报为准。
研报：https://haimao.app/posts/82
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from anomaly_toolkit import download_close, hac_regression, kill_check, log_returns


def make_frame(close, window=20):
    """由 ^HSI 收盘价构造检验用数据框（纯函数，不联网）。

    每行是一个有完整窗口且有次日收益的交易日 t：r 为 t 当天对数收益，
    next_r 为下一个交易日的对数收益，breakout/breakdown 为 t 当天的
    突破/破位哑变量，margin 为收盘价超出此前 window 日最高收盘价的
    幅度（破位日为负值方向的幅度，见 margin_down）。
    """
    r = log_returns(close)
    prev_max = close.rolling(window).max().shift(1)
    prev_min = close.rolling(window).min().shift(1)
    d = pd.DataFrame(
        {
            "r": r,
            "next_r": r.shift(-1),
            "breakout": (close > prev_max).astype(float),
            "breakdown": (close < prev_min).astype(float),
            "margin": close / prev_max - 1,
            "margin_down": close / prev_min - 1,
        }
    )
    d = d.dropna(subset=["breakout", "next_r"])
    # rolling().max() 在窗口不足时为 NaN，shift 后首 window 行也被排除；
    # dropna 只筛了 breakout/next_r，breakout 本身由比较产生、首 window
    # 行为 False——因此显式去掉窗口不足的行。
    d = d.loc[close.index[window]:]
    d = d.dropna(subset=["next_r"])
    return d


def first_of_round(mask):
    """连续事件日成串时，只取每轮的第一天（纯函数，不联网）。

    mask 为 0/1 序列；返回同等长度的布尔序列，True 表示该日是新一轮
    的起点（当日为事件日且前一日不是）。
    """
    m = np.asarray(mask, dtype=float)
    prev = np.concatenate([[0.0], m[:-1]])
    return pd.Series((m == 1) & (prev == 0), index=mask.index)


def _group_stats(d, col, label):
    """事件组 vs “正常日子”（既非突破日也非破位日的中间日子）。"""
    ev = d[d[col] == 1]
    nm = d[(d["breakout"] == 0) & (d["breakdown"] == 0)]
    res = hac_regression(d["next_r"], d[col])
    t, p = stats.ttest_ind(ev["next_r"], nm["next_r"], equal_var=False)
    print(
        f"[{label}] 事件 {len(ev)} 天（{len(ev) / len(d) * 100:.2f}%）| "
        f"当日均值 {ev['r'].mean() * 100:.4f}% | "
        f"次日均值 {ev['next_r'].mean() * 100:.4f}% "
        f"中位数 {ev['next_r'].median() * 100:.4f}% "
        f"上涨占比 {(ev['next_r'] > 0).mean() * 100:.1f}%"
    )
    print(
        f"  正常日子次日均值 {nm['next_r'].mean() * 100:.4f}% | "
        f"HAC 系数={res['coef'] * 100:.4f}% t={res['t']:.2f} p={res['p']:.4f} | "
        f"Welch t={t:.2f} p={p:.4f}"
    )
    return ev, nm, res


def _dedup_stats(d, col, label):
    """去重：同一轮连续事件日只计第一天，复核主结果。"""
    starts = first_of_round(d[col])
    ev = d[starts]
    nm = d[(d["breakout"] == 0) & (d["breakdown"] == 0)]
    dummy = starts.astype(float)
    res = hac_regression(d["next_r"], dummy)
    fwd5 = _fwd5(d)
    ev5 = fwd5[starts]
    print(
        f"[去重·{label}] 独立起点 {len(ev)} 个 | "
        f"次日均值 {ev['next_r'].mean() * 100:.4f}% "
        f"中位数 {ev['next_r'].median() * 100:.4f}% "
        f"上涨占比 {(ev['next_r'] > 0).mean() * 100:.1f}% | "
        f"5 日累计均值 {ev5.mean() * 100:.4f}% | "
        f"HAC 系数={res['coef'] * 100:.4f}% t={res['t']:.2f} p={res['p']:.4f}"
    )
    return ev, res


def _fwd5(d):
    """每个事件日之后 5 个交易日的累计对数收益（从次日算起）。"""
    nxt = d["next_r"].values
    out = np.full(len(d), np.nan)
    for i in range(len(d) - 4):
        out[i] = nxt[i : i + 5].sum()
    return pd.Series(out, index=d.index)


def run():
    close = download_close("^HSI", "2000-01-01", "2026-11-01")
    d = make_frame(close, window=20)
    print(
        f"样本：{close.index[0].date()} ~ {close.index[-1].date()}，"
        f"共 {len(close)} 个交易日；检验样本 n={len(d)}"
    )

    ev_bo, nm, res_bo = _group_stats(d, "breakout", "创20日新高（突破日）")
    ev_bd, _, res_bd = _group_stats(d, "breakdown", "创20日新低（破位日，安慰剂）")

    # 突破幅度分层：突破幅度 = 收盘价超出此前 20 日最高收盘价的幅度。
    for lbl, mask in [
        ("<0.5%", (d["margin"] >= 0) & (d["margin"] < 0.005)),
        ("0.5% 至 1.5%", (d["margin"] >= 0.005) & (d["margin"] < 0.015)),
        (">1.5%", d["margin"] >= 0.015),
    ]:
        ev = d[(d["breakout"] == 1) & mask]["next_r"]
        print(
            f"  突破幅度 {lbl}：n={len(ev)} 次日均值 {ev.mean() * 100:.4f}% "
            f"中位数 {ev.median() * 100:.4f}% 上涨占比 {(ev > 0).mean() * 100:.1f}%"
        )

    # 分时段：四段符号是否一致（2022—2026 年是报告指出的反证）。
    for lbl, sub in [
        ("2000-2007", d.loc[:"2007-12-31"]),
        ("2008-2015", d.loc["2008-01-01":"2015-12-31"]),
        ("2016-2021", d.loc["2016-01-01":"2021-12-31"]),
        ("2022-2026", d.loc["2022-01-01":]),
    ]:
        ev = sub[sub["breakout"] == 1]["next_r"]
        bd = sub[sub["breakdown"] == 1]["next_r"]
        print(
            f"  {lbl}：突破日 n={len(ev)} 次日均值 {ev.mean() * 100:.4f}% "
            f"中位数 {ev.median() * 100:.4f}% 上涨占比 {(ev > 0).mean() * 100:.1f}% | "
            f"破位日 n={len(bd)} 次日均值 {bd.mean() * 100:.4f}%"
        )

    # 5 日累计：突破日后 5 个交易日累计收益 vs 正常日子。
    fwd5 = _fwd5(d)
    dd5 = pd.DataFrame(
        {"breakout": d["breakout"], "breakdown": d["breakdown"], "fwd5": fwd5}
    ).dropna()
    ev5 = dd5[dd5["breakout"] == 1]["fwd5"]
    nm5 = dd5[(dd5["breakout"] == 0) & (dd5["breakdown"] == 0)]["fwd5"]
    res5 = hac_regression(dd5["fwd5"], dd5["breakout"])
    print(
        f"[5 日累计] 突破日后 n={len(ev5)} 均值 {ev5.mean() * 100:.4f}% | "
        f"正常日子 {nm5.mean() * 100:.4f}% | "
        f"HAC 系数={res5['coef'] * 100:.4f}% t={res5['t']:.2f} p={res5['p']:.4f}"
    )

    # 去重：连续突破日成串只取每轮第一天；破位组同样去重。
    ev_dd, res_dd = _dedup_stats(d, "breakout", "突破日")
    ev_bd_dd, _ = _dedup_stats(d, "breakdown", "破位日")

    # 60 日新高对照：同一定义，窗口换成 60 个交易日。
    d60 = make_frame(close, window=60)
    print(f"[60 日窗口] 检验样本 n={len(d60)}")
    ev60, _, res60 = _group_stats(d60, "breakout", "创60日新高（全部计数）")
    ev60_bd, _, _ = _group_stats(d60, "breakdown", "创60日新低（全部计数）")
    ev60_dd, res60_dd = _dedup_stats(d60, "breakout", "60日突破日")
    ev60_bd_dd, _ = _dedup_stats(d60, "breakdown", "60日破位日")

    # 最近两次触发事件（供核对）与 2026 年突破日计数。
    bo_days = d[d["breakout"] == 1]
    print("最近两次突破日与其后次日恒指：")
    for dt, row in bo_days.tail(2).iterrows():
        print(
            f"  {dt.date()}：收盘超出此前 20 日最高 {row['margin'] * 100:.4f}%，"
            f"次日恒指 {row['next_r'] * 100:.2f}%"
        )
    n_2026 = int((bo_days.index.year == 2026).sum())
    print(f"2026 年 1—10 月突破日共 {n_2026} 天")

    # 反例：样本里突破后次日最好与最惨的两天。
    best = bo_days["next_r"].idxmax()
    worst = bo_days["next_r"].idxmin()
    print(
        f"反例：{best.date()} 突破后次日涨 "
        f"{bo_days.loc[best, 'next_r'] * 100:.2f}%；"
        f"{worst.date()} 突破后次日跌 "
        f"{bo_days.loc[worst, 'next_r'] * 100:.2f}%"
    )
    print(
        f"突破日后次日下跌占比 {(bo_days['next_r'] < 0).mean() * 100:.1f}%"
    )

    verdict = kill_check(
        [
            {
                "name": "K1 突破日后次日恒指均值 <= 0",
                "killed": ev_bo["next_r"].mean() <= 0,
                "detail": f"突破日后次日均值 {ev_bo['next_r'].mean() * 100:.4f}% vs 正常日子 {nm['next_r'].mean() * 100:.4f}%",
            },
            {
                "name": "K2 破位日后次日恒指同样为正",
                "killed": bool(
                    ev_bd["next_r"].mean() > 0
                    and abs(ev_bd["next_r"].mean())
                    >= 0.5 * abs(ev_bo["next_r"].mean())
                ),
                "detail": f"破位日后次日均值 {ev_bd['next_r'].mean() * 100:.4f}% vs 突破日后 {ev_bo['next_r'].mean() * 100:.4f}%",
            },
            {
                "name": "K3 主检验 HAC 显著性门 |t| >= 1.96",
                "killed": abs(res_bo["t"]) < 1.96,
                "detail": f"HAC 系数={res_bo['coef'] * 100:.4f}% t={res_bo['t']:.2f} p={res_bo['p']:.4f}",
            },
        ]
    )
    print(verdict["summary"])


if __name__ == "__main__":
    run()
