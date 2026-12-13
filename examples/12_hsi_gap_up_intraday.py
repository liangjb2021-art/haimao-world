"""案例 12：恒指跳空高开超过 1% 后，盘中还会继续涨吗？（2000—2026）

“高开高走”是盘口最顺口的说法：开盘跳空高开，说明隔夜的好消息
已经有人抢着定价，买方占了上风，当天盘中理应接着涨。本案例检验
这个说法。
数据：Yahoo Finance 日度开盘价与收盘价，^HSI（恒生指数），2000 年
1 月 3 日—2026 年 11 月 2 日共 6611 个交易日；需要前一收盘价，
检验样本自 2000 年 1 月 4 日起共 6610 天。所有收益均为对数收益。
一处补丁如实交代：研报写作时 Yahoo 对 2026 年 11 月 2 日只返回了
开盘/最高/最低，收盘价为空；研报中该日收盘价 23393.32 点取自当日
多家收盘报道。本脚本直接用 download_ohlc 下载并 dropna，若 Yahoo
至今仍缺该行，样本会少一个正常日子，数字与研报有极小出入。
事前定义：
  缺口 = 当日开盘价相对前一收盘价的对数收益；
  盘中收益 = 当日收盘价相对开盘价的对数收益；
  全日收益 = 收盘价相对前一收盘价的对数收益（= 缺口 + 盘中）。
  高开日：缺口 >= +1%（n=686，占样本 10.4%）；
  低开日（安慰剂对照）：缺口 <= -1%（n=634）；
  其余为正常日子（n=5290）。
  检验：盘中收益对高开哑变量回归，Newey-West（5 阶滞后）标准误。
预注册杀死条件（原假设：高开日当天盘中收益为正，且高于正常日子）：
  K1：高开日盘中均值 <= 0，则原假设被否决；
  K2（安慰剂）：低开日盘中同样为正，且幅度不小于高开日盘中涨幅的
      一半，则“盘中上涨”不是高开特有的效应，原假设的表述被否决；
  K3（稳健性门）：与正常日子比较的 Welch 检验或去重后（连续高开
      只取每轮第一天）HAC 检验任一未达常规显著水平（p >= 0.05），
      则原假设作为可用的预测主张不成立。
原文结论（2026-11-03 报告快照，n=6610，高开日 686 天）：K1、K2
均未触发，但 K3 触发——高开日盘中均值 +0.0573%，中位数 -0.0017%，
恰好一半日子盘中是跌的（343/686）；正常日子盘中 -0.0442%，低开日
-0.1380%。主检验 HAC 系数 +0.1115%，t=2.00，p=0.045，刚过线；
但 Welch（高开 vs 正常）t=1.81，p=0.070 不显著，连续缺口回归
系数 +0.0433，t=1.81，p=0.071 同样不显著，去重后（571 轮）盘中
+0.0514%，HAC t=1.78，p=0.075。没有剂量反应：缺口 +1% 至 +2%
（n=540）盘中 +0.0615%，缺口 >+2%（n=146）盘中 +0.0418%，中位数
-0.0574%；低开那边缺口 -2% 至 -1%（n=474）盘中 -0.1931%，缺口
<-2%（n=160）盘中反而 +0.0254%。分时段方向来回翻：2000—2007 年
（n=170）+0.1909%，2008—2015 年（n=269）-0.0138%，2016—2021 年
（n=113）-0.0454%，2022—2026 年（n=134）+0.1170%。全日收益几乎
全是缺口本身：高开日缺口均值 +1.7002%，全日 +1.7575%，盘中只添
零头；缺口与盘中收益相关系数只有 +0.04，与全日收益 +0.69。次日
（次要结果，只作对照）高开日后平均 +0.1398%，HAC t=2.09，
p=0.036，但属事后第二个结果，不作独立发现。最近两次触发：
2026-10-21 缺口 +1.13%，盘中跌 2.04%，次日再跌 3.08%；
2026-10-16 缺口 +1.07%，盘中跌 0.56%，次日跌 1.33%。极端值集中
在危机里：高开日盘中最惨 2008-09-17 盘中跌 5.80%，最好
2008-10-28 盘中涨 12.16%。结论：效应小到不能用——0.06 个百分点
的中位数为负的均值，扣掉成本与买卖价差后什么也不剩，开盘价已把
隔夜消息定价完了。
注：之后重跑会延长样本，数字会小幅移动；docstring 中的数字以研报为准。
研报：https://haimao.app/posts/87
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from anomaly_toolkit import download_ohlc, hac_regression, kill_check


def make_frame(ohlc):
    """由 ^HSI 开盘/收盘价构造检验用数据框（纯函数，不联网）。

    每行是一个有前一收盘价的交易日 t：gap 为缺口（开盘 vs 前收），
    intra 为盘中收益（收盘 vs 开盘），total 为全日收益，next_total
    为次日全日收益，gap_up/gap_down 为高开/低开哑变量。
    """
    o, c = ohlc["Open"], ohlc["Close"]
    d = pd.DataFrame(
        {
            "open": o,
            "close": c,
            "gap": np.log(o / c.shift(1)),
            "intra": np.log(c / o),
            "total": np.log(c / c.shift(1)),
        }
    )
    d["next_total"] = d["total"].shift(-1)
    d["gap_up"] = (d["gap"] >= 0.01).astype(float)
    d["gap_down"] = (d["gap"] <= -0.01).astype(float)
    return d.dropna(subset=["gap", "intra", "total"])


def first_of_round(mask):
    """连续事件日成串时，只取每轮的第一天（纯函数，不联网）。"""
    m = np.asarray(mask, dtype=float)
    prev = np.concatenate([[0.0], m[:-1]])
    return pd.Series((m == 1) & (prev == 0), index=mask.index)


def _stats(s):
    return (
        f"n={len(s)} 均值 {s.mean() * 100:+.4f}% "
        f"中位数 {s.median() * 100:+.4f}% 上涨占比 {(s > 0).mean() * 100:.1f}%"
    )


def run():
    ohlc = download_ohlc("^HSI", "2000-01-01", "2026-11-03")
    d = make_frame(ohlc)
    print(
        f"样本：{ohlc.index[0].date()} ~ {ohlc.index[-1].date()}，"
        f"共 {len(ohlc)} 个交易日；检验样本 n={len(d)}"
    )
    print(
        f"相关系数：corr(缺口, 盘中)={d['gap'].corr(d['intra']):+.4f}，"
        f"corr(缺口, 全日)={d['gap'].corr(d['total']):+.4f}"
    )

    up = d[d["gap_up"] == 1]
    down = d[d["gap_down"] == 1]
    normal = d[(d["gap_up"] == 0) & (d["gap_down"] == 0)]
    for label, g in [("跳空高开 >= +1%", up), ("跳空低开 <= -1%（安慰剂）", down),
                     ("正常日子", normal)]:
        print(
            f"[{label}] {len(g)} 天 | 缺口均值 {g['gap'].mean() * 100:+.4f}% | "
            f"盘中 {_stats(g['intra'])} | 全日均值 {g['total'].mean() * 100:+.4f}%"
        )

    res = hac_regression(d["intra"], d["gap_up"])
    t_w, p_w = stats.ttest_ind(up["intra"], normal["intra"], equal_var=False)
    print(
        f"[主检验] HAC 系数={res['coef'] * 100:+.4f}% t={res['t']:.2f} "
        f"p={res['p']:.4f} | Welch（高开 vs 正常）t={t_w:.2f} p={p_w:.4f}"
    )
    res_down = hac_regression(d["intra"], d["gap_down"])
    print(
        f"[安慰剂] 低开 HAC 系数={res_down['coef'] * 100:+.4f}% "
        f"t={res_down['t']:.2f} p={res_down['p']:.4f}"
    )
    res_cont = hac_regression(d["intra"], d["gap"])
    print(
        f"[连续回归] 盘中 ~ 缺口：系数={res_cont['coef']:+.4f} "
        f"t={res_cont['t']:.2f} p={res_cont['p']:.4f}"
    )

    # 缺口幅度分层：剂量反应。
    for label, mask in [
        ("缺口 +1% 至 +2%", (d["gap"] >= 0.01) & (d["gap"] < 0.02)),
        ("缺口 > +2%", d["gap"] >= 0.02),
        ("缺口 -2% 至 -1%", (d["gap"] > -0.02) & (d["gap"] <= -0.01)),
        ("缺口 < -2%", d["gap"] <= -0.02),
    ]:
        print(f"  {label}：盘中 {_stats(d.loc[mask, 'intra'])}")

    # 分时段：四段符号是否一致。
    for label, sub in [
        ("2000-2007", d.loc[:"2007-12-31"]),
        ("2008-2015", d.loc["2008-01-01":"2015-12-31"]),
        ("2016-2021", d.loc["2016-01-01":"2021-12-31"]),
        ("2022-2026", d.loc["2022-01-01":]),
    ]:
        u = sub[sub["gap_up"] == 1]["intra"]
        dn = sub[sub["gap_down"] == 1]["intra"]
        print(
            f"  {label}：高开盘中 {_stats(u)} | 低开 n={len(dn)} "
            f"盘中均值 {dn.mean() * 100:+.4f}%"
        )

    # 去重：连续高开只取每轮第一天。
    starts = first_of_round(d["gap_up"])
    res_dd = hac_regression(d["intra"], starts.astype(float))
    print(
        f"[去重] 独立起点 {int(starts.sum())} 轮 | 高开盘中 "
        f"{_stats(d.loc[starts, 'intra'])} | HAC 系数="
        f"{res_dd['coef'] * 100:+.4f}% t={res_dd['t']:.2f} p={res_dd['p']:.4f}"
    )

    # 次日全日收益（次要结果，只作对照，不作独立发现）。
    res_next = hac_regression(d["next_total"], d["gap_up"])
    print(
        f"[次日·对照] 高开日后次日 {_stats(up['next_total'].dropna())} | "
        f"正常日子次日均值 {normal['next_total'].mean() * 100:+.4f}% | "
        f"HAC 系数={res_next['coef'] * 100:+.4f}% t={res_next['t']:.2f} "
        f"p={res_next['p']:.4f}"
    )

    print("最近两次高开日：")
    for dt, row in up.tail(2).iterrows():
        print(
            f"  {dt.date()}：缺口 {row['gap'] * 100:+.2f}%，"
            f"盘中 {row['intra'] * 100:+.2f}%，全日 {row['total'] * 100:+.2f}%，"
            f"次日 {row['next_total'] * 100:+.2f}%"
        )
    worst = up["intra"].idxmin()
    best = up["intra"].idxmax()
    print(
        f"极端值：高开日盘中最惨 {worst.date()} {up.loc[worst, 'intra'] * 100:+.2f}%；"
        f"最好 {best.date()} {up.loc[best, 'intra'] * 100:+.2f}%"
    )

    verdict = kill_check(
        [
            {
                "name": "K1 高开日盘中均值 <= 0",
                "killed": bool(up["intra"].mean() <= 0),
                "detail": f"高开日盘中均值 {up['intra'].mean() * 100:+.4f}%"
                f"（中位数 {up['intra'].median() * 100:+.4f}%）vs 正常日子 "
                f"{normal['intra'].mean() * 100:+.4f}%",
            },
            {
                "name": "K2 低开日盘中同样为正（安慰剂）",
                "killed": bool(
                    down["intra"].mean() > 0
                    and abs(down["intra"].mean()) >= 0.5 * abs(up["intra"].mean())
                ),
                "detail": f"低开日盘中均值 {down['intra'].mean() * 100:+.4f}% "
                f"vs 高开日 {up['intra'].mean() * 100:+.4f}%",
            },
            {
                "name": "K3 稳健性门（Welch 与去重 HAC 均须 p < 0.05）",
                "killed": bool(p_w >= 0.05 or res_dd["p"] >= 0.05),
                "detail": f"Welch p={p_w:.4f}，去重 HAC p={res_dd['p']:.4f}，"
                f"主检验 HAC p={res['p']:.4f}",
            },
        ]
    )
    print(verdict["summary"])


if __name__ == "__main__":
    run()
