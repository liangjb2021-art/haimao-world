"""案例 13：上证指数 RSI 跌破 30 进入超卖后，真的会反弹吗？（2000—2026）

“跌多了就会弹”是交易里最顺口的说法之一：RSI 跌破 30，说明过去
两周卖盘占了绝对上风，卖得过头了，接下来理应反弹。本案例检验
这个说法。
数据：Yahoo Finance 日度收盘价，000001.SS（上证指数），2000 年
1 月 4 日—2026 年 11 月 3 日共 6495 个交易日。所有收益均为对数
收益。一处补丁如实交代：研报写作时 Yahoo 对 2026 年 11 月 3 日
只返回了开盘/最高/最低，收盘价为空；研报中该日收盘价 3608.10 点
取自当日多家收盘报道。本脚本直接用 download_close 下载（样本
截至 2026 年 11 月 3 日）；Yahoo 现已补齐该行，收盘价与研报补丁
一致，数字可与研报逐项核对。
事前定义：
  RSI(14) 为 Wilder 定义：14 日平均涨幅与平均跌幅之比换算，平均
  用指数平滑（alpha=1/14），前 14 个涨跌幅为预热期，第一个 RSI
  值出现在 2000 年 1 月 24 日。RSI 只用截至当日的收盘价计算。
  超卖日：当日收盘 RSI <= 30（n=295，占检验样本 4.6%）；
  超买日（镜像对照）：RSI >= 70（n=576）；
  正常日子：30 < RSI < 70（n=5609）。
  结果看次日收盘到收盘收益（主结果）与 5 日收益（次要结果，
  窗口重叠）。检验：次日收益对超卖哑变量回归，Newey-West
  （5 阶滞后）标准误。
预注册杀死条件（原假设：超卖日之后指数反弹，次日与 5 日平均
收益为正且高于正常日子）：
  K1：超卖日次日均值 <= 0，则原假设被否决；
  K2（镜像对照）：超买日次日均值同样为正，且不小于超卖日次日
      均值的一半，则“次日上涨”不是超卖特有的效应，原假设作为
      均值回归的表述被否决（纯均值回归要求超买之后应该跌）；
  K3（稳健性门）：去重后（连续超卖只取每轮第一天）HAC 检验未达
      常规显著水平（p >= 0.05），则原假设作为可用的预测主张
      不成立。
原文结论（2026-11-04 报告快照，检验样本 n=6480）：K1 未触发，
K2、K3 触发——超卖日次日平均涨 0.3078%（中位数 +0.3801%，
62.4% 的日子是涨的），HAC 系数 +0.3080%，t=2.75，p=0.006；
5 日平均涨 0.8127%。但超买日次日也涨 0.1588%，超过 K2 门槛
（超卖均值的一半 +0.1539%），5 日涨 0.9569%，比超卖组还高；
超卖与超买的次日差距只有 0.1490 个百分点，Welch t=1.03，
p=0.30 不显著。连续回归指向动量而非均值回归：次日收益对 RSI
水平的 HAC 系数 +0.00414%/点，t=2.82，p=0.005。没有干净的
剂量反应：RSI<20 只有 11 天，次日均值 +1.5230% 但中位数为负；
RSI 20—30（n=284）次日 +0.2607%；阈值放宽到 35（n=747）次日
只剩 +0.0657%。分时段超卖组次日始终为正（+0.26% 至 +0.39%），
但超买组四个时段同样全是正的。去重后 295 个超卖日只剩 128 轮
独立起点，次日均值 +0.2387%，HAC t=1.26，p=0.21 不显著。
最近触发：2026-10-30 RSI 28.33，次日涨 1.08%；2026-10-27
RSI 29.13，次日涨 0.91%，5 日却跌 1.11%。极端值集中在危机里：
超卖日次日最惨 2015-08-24 后跌 7.94%，最好 2001-10-22 后涨
9.40%；次日标准差 2.18%，是均值的 7 倍。结论：超卖之后次日
多数是涨的，这句话没错；但两头都涨，“超卖”本身不是一个独特
的、可拿去用的信号。
注：之后重跑会延长样本，数字会小幅移动；docstring 中的数字以研报为准。
研报：https://haimao.app/posts/91
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from anomaly_toolkit import download_close, hac_regression, kill_check


def rsi_wilder(close, n=14):
    """Wilder RSI(n)：涨跌幅的指数平滑（alpha=1/n）之比换算（纯函数）。

    前 n 个涨跌幅为预热期（min_periods=n），无未来信息：
    RSI_t 只用截至 t 日的收盘价。
    """
    d = close.diff()
    up = d.clip(lower=0)
    dn = -d.clip(upper=0)
    ru = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rd = dn.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + ru / rd)


def make_frame(close):
    """由上证指数收盘价构造检验用数据框（纯函数，不联网）。

    每行是一个 RSI 与次日收益均有定义的交易日 t：rsi 为当日
    Wilder RSI(14)，ret 为当日收益，fwd1/fwd5 为次日/5 日收益，
    oversold/overbought 为超卖/超买哑变量。
    """
    d = pd.DataFrame({"close": close})
    d["rsi"] = rsi_wilder(d["close"])
    d["ret"] = np.log(d["close"] / d["close"].shift(1))
    d["fwd1"] = d["ret"].shift(-1)
    d["fwd5"] = np.log(d["close"].shift(-5) / d["close"])
    d["oversold"] = (d["rsi"] <= 30).astype(float)
    d["overbought"] = (d["rsi"] >= 70).astype(float)
    return d.dropna(subset=["rsi", "ret", "fwd1"])


def first_of_round(mask):
    """连续事件日成串时，只取每轮的第一天（纯函数，不联网）。"""
    m = np.asarray(mask, dtype=float)
    prev = np.concatenate([[0.0], m[:-1]])
    return pd.Series((m == 1) & (prev == 0), index=mask.index)


def _stats(s):
    s = s.dropna()
    return (
        f"n={len(s)} 均值 {s.mean() * 100:+.4f}% "
        f"中位数 {s.median() * 100:+.4f}% 上涨占比 {(s > 0).mean() * 100:.1f}%"
    )


def run():
    close = download_close("000001.SS", "2000-01-01", "2026-11-04")
    d = make_frame(close)
    print(
        f"样本：{close.index[0].date()} ~ {close.index[-1].date()}，"
        f"共 {len(close)} 个交易日；检验样本 n={len(d)}"
    )

    ov = d[d["oversold"] == 1]
    ob = d[d["overbought"] == 1]
    normal = d[(d["rsi"] > 30) & (d["rsi"] < 70)]
    for label, g in [("超卖 RSI <= 30", ov), ("超买 RSI >= 70（镜像）", ob),
                     ("正常 30 < RSI < 70", normal)]:
        print(f"[{label}] {len(g)} 天 | 次日 {_stats(g['fwd1'])} | "
              f"5 日 {_stats(g['fwd5'])}")

    res = hac_regression(d["fwd1"], d["oversold"])
    res5 = hac_regression(d["fwd5"], d["oversold"])
    t_w, p_w = stats.ttest_ind(ov["fwd1"], normal["fwd1"], equal_var=False)
    print(
        f"[主检验] 次日 HAC 系数={res['coef'] * 100:+.4f}% t={res['t']:.2f} "
        f"p={res['p']:.4f} | Welch（超卖 vs 正常）t={t_w:.2f} p={p_w:.4f} | "
        f"5 日 HAC 系数={res5['coef'] * 100:+.4f}% t={res5['t']:.2f} "
        f"p={res5['p']:.4f}"
    )
    res_ob = hac_regression(d["fwd1"], d["overbought"])
    res_ob5 = hac_regression(d["fwd5"], d["overbought"])
    t_m, p_m = stats.ttest_ind(ov["fwd1"], ob["fwd1"], equal_var=False)
    t_m5, p_m5 = stats.ttest_ind(
        ov["fwd5"].dropna(), ob["fwd5"].dropna(), equal_var=False)
    print(
        f"[镜像] 超买次日 HAC 系数={res_ob['coef'] * 100:+.4f}% "
        f"t={res_ob['t']:.2f} p={res_ob['p']:.4f} | 5 日 HAC "
        f"系数={res_ob5['coef'] * 100:+.4f}% t={res_ob5['t']:.2f} "
        f"p={res_ob5['p']:.4f}"
    )
    print(
        f"[超卖 vs 超买] 次日差距 {(ov['fwd1'].mean() - ob['fwd1'].mean()) * 100:+.4f}% "
        f"Welch t={t_m:.2f} p={p_m:.4f} | 5 日差距 "
        f"{(ov['fwd5'].mean() - ob['fwd5'].mean()) * 100:+.4f}% "
        f"t={t_m5:.2f} p={p_m5:.4f}"
    )
    res_cont = hac_regression(d["fwd1"], d["rsi"])
    print(
        f"[连续回归] 次日 ~ RSI 水平：系数={res_cont['coef'] * 100:+.5f}%/点 "
        f"t={res_cont['t']:.2f} p={res_cont['p']:.4f} | "
        f"corr(RSI, 次日)={d['rsi'].corr(d['fwd1']):+.4f}"
    )

    # RSI 分层与阈值敏感性：剂量反应。
    for label, mask in [
        ("RSI < 20", d["rsi"] < 20),
        ("RSI 20-30", (d["rsi"] >= 20) & (d["rsi"] <= 30)),
        ("RSI 70-80", (d["rsi"] >= 70) & (d["rsi"] < 80)),
        ("RSI >= 80", d["rsi"] >= 80),
        ("RSI <= 25", d["rsi"] <= 25),
        ("RSI <= 35", d["rsi"] <= 35),
    ]:
        g = d[mask]
        print(f"  {label}：次日 {_stats(g['fwd1'])} | 5 日均值 "
              f"{g['fwd5'].mean() * 100:+.4f}%")

    # 分时段：超卖与镜像组符号是否一致。
    for label, sub in [
        ("2000-2007", d.loc[:"2007-12-31"]),
        ("2008-2015", d.loc["2008-01-01":"2015-12-31"]),
        ("2016-2021", d.loc["2016-01-01":"2021-12-31"]),
        ("2022-2026", d.loc["2022-01-01":]),
    ]:
        o = sub[sub["oversold"] == 1]
        b = sub[sub["overbought"] == 1]
        nm = sub[(sub["rsi"] > 30) & (sub["rsi"] < 70)]
        print(
            f"  {label}：超卖次日 {_stats(o['fwd1'])} 5 日均值 "
            f"{o['fwd5'].mean() * 100:+.4f}% | 超买 n={len(b)} 次日均值 "
            f"{b['fwd1'].mean() * 100:+.4f}% | 正常次日均值 "
            f"{nm['fwd1'].mean() * 100:+.4f}%"
        )

    # 去重：连续超卖只取每轮第一天。
    starts = first_of_round(d["oversold"])
    res_dd = hac_regression(d["fwd1"], starts.astype(float))
    res_dd5 = hac_regression(d["fwd5"], starts.astype(float))
    print(
        f"[去重] 独立起点 {int(starts.sum())} 轮 | 超卖次日 "
        f"{_stats(d.loc[starts, 'fwd1'])} | HAC 系数="
        f"{res_dd['coef'] * 100:+.4f}% t={res_dd['t']:.2f} p={res_dd['p']:.4f} | "
        f"5 日 HAC t={res_dd5['t']:.2f} p={res_dd5['p']:.4f}"
    )

    print("最近两次超卖日：")
    for dt, row in ov.tail(2).iterrows():
        fwd5 = f"{row['fwd5'] * 100:+.2f}%" if pd.notna(row["fwd5"]) else "NA"
        print(
            f"  {dt.date()}：收盘 {row['close']:.2f}，RSI {row['rsi']:.2f}，"
            f"当日 {row['ret'] * 100:+.2f}%，次日 {row['fwd1'] * 100:+.2f}%，"
            f"5 日 {fwd5}"
        )
    worst = ov["fwd1"].idxmin()
    best = ov["fwd1"].idxmax()
    print(
        f"极端值：超卖日次日最惨 {worst.date()} {ov.loc[worst, 'fwd1'] * 100:+.2f}%；"
        f"最好 {best.date()} {ov.loc[best, 'fwd1'] * 100:+.2f}%；"
        f"次日标准差 {ov['fwd1'].std() * 100:.2f}%"
    )

    verdict = kill_check(
        [
            {
                "name": "K1 超卖日次日均值 <= 0",
                "killed": bool(ov["fwd1"].mean() <= 0),
                "detail": f"超卖日次日均值 {ov['fwd1'].mean() * 100:+.4f}%"
                f"（中位数 {ov['fwd1'].median() * 100:+.4f}%）vs 正常日子 "
                f"{normal['fwd1'].mean() * 100:+.4f}%",
            },
            {
                "name": "K2 超买日次日同样为正（镜像对照）",
                "killed": bool(
                    ob["fwd1"].mean() > 0
                    and ob["fwd1"].mean() >= 0.5 * ov["fwd1"].mean()
                ),
                "detail": f"超买日次日均值 {ob['fwd1'].mean() * 100:+.4f}% "
                f"vs 超卖日 {ov['fwd1'].mean() * 100:+.4f}%（门槛为其一半 "
                f"{0.5 * ov['fwd1'].mean() * 100:+.4f}%）；5 日超买 "
                f"{ob['fwd5'].mean() * 100:+.4f}% vs 超卖 "
                f"{ov['fwd5'].mean() * 100:+.4f}%",
            },
            {
                "name": "K3 稳健性门（去重后 HAC 须 p < 0.05）",
                "killed": bool(res_dd["p"] >= 0.05),
                "detail": f"去重 {int(starts.sum())} 轮，HAC p={res_dd['p']:.4f}，"
                f"主检验 HAC p={res['p']:.4f}",
            },
        ]
    )
    print(verdict["summary"])


if __name__ == "__main__":
    run()
