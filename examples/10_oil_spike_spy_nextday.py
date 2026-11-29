"""案例 10：油价单日暴涨 4% 后，美股次日真的会跌吗？（2000—2026）

教科书直觉：原油涨价推高通胀预期、收紧流动性，股市理应次日承压。
本案例检验这条最直觉的成本冲击叙事。
数据：Yahoo Finance 日度调整后收盘价，CL=F（WTI 原油连续期货合约）、
SPY、XLE（能源行业 ETF）。CL=F 序列自 2000 年 8 月 23 日起，对齐后
样本共 6572 个交易日，事件日期 2000 年 8 月 24 日—2026 年 10 月 29 日。
收益均为对数收益。
时序定义（检验前固定，关键细节）：原油期货接近 24 小时交易，其日度
“收盘价”是一个任意时点的快照，与美股收盘的先后关系并不干净。
为保守起见，“次日”严格定义为：日历日期严格晚于油价事件日的第一个
SPY 交易日。同一交易日的 SPY 与 XLE 表现只作对照，不作为主检验。
事前定义：
  飙升日：CL=F 当日对数收益 >= +4%（约为日收益标准差 2.63% 的 1.52 倍，
      共 265 天，占样本 4.03%）；
  暴跌日（安慰剂对照）：CL=F 当日对数收益 <= -4%（共 305 天）。
  检验：次日 SPY 收益对飙升日哑变量回归，Newey-West（5 阶滞后）标准误。
预注册杀死条件（原假设：飙升日后次日 SPY 为负，且低于正常日子）：
  K1：飙升日后次日 SPY 均值 >= 0，则原假设被否决；
  K2（安慰剂）：暴跌日后次日 SPY 同样为负，且幅度不小于飙升日后
      跌幅的一半，则“次日下跌”不是飙升特有的效应，原假设的表述被否决；
  K3（显著性门槛）：主检验 HAC 回归系数未达常规显著水平（|t| < 1.96），
      则原假设作为可检验的预测主张同样不成立。
原文结论（2026-10-30 报告快照，n=6572，飙升日 265 天）：K1、K2 均未触发
（均值确实为负，暴跌日后次日为正），但 K3 触发——HAC 系数 -0.0871%，
t=-0.94，p=0.35，远未显著。飙升日后次日 SPY 均值 -0.0529%（中位数
+0.0051%，下跌 49.4%），正常日子 +0.0266%；Welch t=-0.81，p=0.42。
安慰剂暴跌日 n=305，次日 SPY 均值 +0.1828%（中位数 +0.1360%，下跌
43.3%），HAC 系数 +0.1596%，t=1.48，p=0.14，同样不显著，符号相反。
连续回归斜率 -0.0146，t=-2.02，p=0.044，勉强过线，与哑变量主检验的
结论不一致，不宜当作稳健证据。分层无干净剂量反应：+4% 至 +6%
（n=184）次日 +0.0256%，+6% 至 +8%（n=38）-0.1438%，>=+8%（n=43）
-0.3086%，但中位数只有 +0.0050%。分时段符号来回翻：2000—2007 年
（n=66）-0.0347%，2008—2015 年（n=79）-0.2232%，2016—2021 年（n=62）
+0.1146%，2022—2026 年（n=58）-0.0208%。5 日累计：飙升日后 +0.1888%，
正常日子 +0.1437%，没有迟到的拖累。去重后结论不变（265 天映射到
265 个不同次日）。剔除 2020 年（241 天）次日均值 -0.0579%，结论一模一样。
机制检验拆穿了“次日承压”的故事：飙升日当天 SPY 平均 +0.4537%
（正常日子 +0.0479%），XLE 平均 +1.9950%（正常日子 +0.0681%）——
油价大涨的日子美股当天是涨的，能源股更是大涨；但这份受益没有延续到
次日，XLE 次日平均 -0.0004%（正常日子 +0.0322%）。
注：之后重跑会延长样本，数字会小幅移动；docstring 中的数字以研报为准。
研报：https://haimao.app/posts/73
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from anomaly_toolkit import download_close, hac_regression, kill_check, log_returns


def map_next_day(oil_index, spy_index):
    """对每个油价交易日，返回日历日期严格晚于它的第一个 SPY 交易日位置。

    纯函数，不联网。返回与 oil_index 等长的整数数组，-1 表示其后没有
    SPY 交易日（样本末尾）。
    """
    oil_vals = np.asarray(oil_index.values)
    spy_vals = np.asarray(spy_index.values)
    pos = np.searchsorted(spy_vals, oil_vals, side="right")
    pos = np.where(pos < len(spy_vals), pos, -1)
    return pos


def make_frame(oil_close, spy_close, xle_close):
    """由 CL=F、SPY、XLE 的收盘价构造检验用数据框（纯函数，不联网）。

    每行是一个油价交易日 t：r_oil 为 t 当天收益，next_spy 为 t 之后第一个
    SPY 交易日的收益，same_spy 为 t 当天（若为 SPY 交易日）的收益；
    next_xle / same_xle 同理。XLE 与 SPY 交易日历相同，复用同一映射。
    """
    r_oil = log_returns(oil_close)
    r_spy = log_returns(spy_close)
    r_xle = log_returns(xle_close)
    pos = map_next_day(r_oil.index, r_spy.index)
    valid = pos >= 0
    next_spy = pd.Series(np.nan, index=r_oil.index, dtype=float)
    next_spy.iloc[np.where(valid)[0]] = r_spy.values[pos[valid]]
    next_xle = pd.Series(np.nan, index=r_oil.index, dtype=float)
    next_xle.iloc[np.where(valid)[0]] = r_xle.values[pos[valid]]
    d = pd.DataFrame(
        {"r_oil": r_oil, "next_spy": next_spy, "next_xle": next_xle}
    )
    d["same_spy"] = r_spy.reindex(d.index)
    d["same_xle"] = r_xle.reindex(d.index)
    d = d.dropna(subset=["next_spy"])
    d["spike"] = (d["r_oil"] >= 0.04).astype(float)
    d["plunge"] = (d["r_oil"] <= -0.04).astype(float)
    return d, r_spy


def _report(d, col, label, outcome="next_spy"):
    """事件组 vs “正常日子”（既非飙升日也非暴跌日的中间日子）。

    报告中的“正常日子”就是中间日子。HAC 回归仍在全样本上跑，与报告一致。
    """
    ev = d[d[col] == 1][outcome]
    nm = d[(d["spike"] == 0) & (d["plunge"] == 0)][outcome]
    res = hac_regression(d[outcome], d[col])
    t, p = stats.ttest_ind(ev, nm, equal_var=False)
    print(
        f"[{label}] 事件 {len(ev)} 天（{len(ev) / len(d) * 100:.2f}%）| "
        f"次日 SPY 均值 {ev.mean() * 100:.4f}% 中位数 {ev.median() * 100:.4f}% "
        f"下跌占比 {(ev < 0).mean() * 100:.1f}%"
    )
    print(
        f"  正常日子次日均值 {nm.mean() * 100:.4f}% | "
        f"HAC 系数={res['coef'] * 100:.4f}% t={res['t']:.2f} p={res['p']:.4f} | "
        f"Welch t={t:.2f} p={p:.4f}"
    )
    return ev, nm, res


def run():
    oil = download_close("CL=F", "2000-01-01", "2026-11-01")
    spy = download_close("SPY", "2000-01-01", "2026-11-01")
    xle = download_close("XLE", "2000-01-01", "2026-11-01")
    d, r_spy = make_frame(oil, spy, xle)
    print(f"样本：{d.index[0].date()} ~ {d.index[-1].date()}，n={len(d)}")
    print(
        f"油价日对数收益标准差 {d['r_oil'].std() * 100:.3f}%；"
        f"+4% 约为 {0.04 / d['r_oil'].std():.2f} 个标准差"
    )

    ev_sp, nm_sp, res_sp = _report(d, "spike", "飙升日 (>=+4%)")
    ev_pl, nm_pl, res_pl = _report(d, "plunge", "暴跌日 (<=-4%，安慰剂)")

    # 连续回归：次日 SPY 收益对油价当日收益的斜率。
    res_c = hac_regression(d["next_spy"], d["r_oil"])
    corr = d["next_spy"].corr(d["r_oil"])
    print(
        f"[连续回归] 斜率={res_c['coef']:.4f} t={res_c['t']:.2f} "
        f"p={res_c['p']:.4f} | 相关系数={corr:.4f}"
    )

    # 严重程度分层：涨得越猛，次日跟跌是否单调递增；暴跌一侧是否对称。
    for lbl, mask in [
        ("+4% 至 +6%", (d["r_oil"] >= 0.04) & (d["r_oil"] < 0.06)),
        ("+6% 至 +8%", (d["r_oil"] >= 0.06) & (d["r_oil"] < 0.08)),
        (">= +8%", d["r_oil"] >= 0.08),
    ]:
        ev = d[mask]["next_spy"]
        print(
            f"  {lbl}：n={len(ev)} 次日 SPY 均值 {ev.mean() * 100:.4f}% "
            f"中位数 {ev.median() * 100:.4f}% 下跌占比 {(ev < 0).mean() * 100:.1f}%"
        )
    for lbl, mask in [
        ("-6% 至 -4%", (d["r_oil"] <= -0.04) & (d["r_oil"] > -0.06)),
        ("-8% 至 -6%", (d["r_oil"] <= -0.06) & (d["r_oil"] > -0.08)),
        ("<= -8%", d["r_oil"] <= -0.08),
    ]:
        ev = d[mask]["next_spy"]
        print(f"  {lbl}：n={len(ev)} 次日 SPY 均值 {ev.mean() * 100:.4f}%")

    # 分时段：四段符号是否一致（2016—2021 年是报告指出的反证）。
    for lbl, sub in [
        ("2000-2007", d.loc[:"2007-12-31"]),
        ("2008-2015", d.loc["2008-01-01":"2015-12-31"]),
        ("2016-2021", d.loc["2016-01-01":"2021-12-31"]),
        ("2022-2026", d.loc["2022-01-01":]),
    ]:
        ev = sub[sub["spike"] == 1]["next_spy"]
        pl = sub[sub["plunge"] == 1]["next_spy"]
        print(
            f"  {lbl}：飙升日 n={len(ev)} 次日 SPY 均值 {ev.mean() * 100:.4f}% | "
            f"暴跌日 n={len(pl)} 次日均值 {pl.mean() * 100:.4f}%"
        )

    # 5 日累计：飙升日后 5 个 SPY 交易日累计收益 vs 正常日子。
    pos = map_next_day(d.index, r_spy.index)
    fwd5 = pd.Series(np.nan, index=d.index, dtype=float)
    for i, p in enumerate(pos):
        if 0 <= p and p + 5 <= len(r_spy):
            fwd5.iloc[i] = r_spy.values[p : p + 5].sum()
    dd5 = pd.DataFrame(
        {"spike": d["spike"], "plunge": d["plunge"], "fwd5": fwd5}
    ).dropna()
    ev5 = dd5[dd5["spike"] == 1]["fwd5"]
    nm5 = dd5[(dd5["spike"] == 0) & (dd5["plunge"] == 0)]["fwd5"]
    print(
        f"[5 日累计] 飙升日后 n={len(ev5)} 均值 {ev5.mean() * 100:.4f}% | "
        f"正常日子 {nm5.mean() * 100:.4f}%"
    )

    # 去重：同一 SPY 交易日被多个飙升日映射时只计第一次。
    # 注意：先筛出飙升日再去重——若对全样本去重，飙升日会因其映射的次日
    # 已被更早的非飙升日占用而被误删（案例 08 的教训）。
    pos_all = map_next_day(d.index, r_spy.index)
    nxt_dates = pd.Series(
        np.where(pos_all >= 0, r_spy.index.values[np.maximum(pos_all, 0)], pd.NaT),
        index=d.index,
    )
    sp = d[d["spike"] == 1].assign(nxt=pd.to_datetime(nxt_dates))
    dedup = sp.drop_duplicates(subset=["nxt"], keep="first")
    ev_dd = dedup["next_spy"]
    print(
        f"[去重] 飙升日映射到 {dedup['nxt'].nunique()} 个不同次日，"
        f"均值 {ev_dd.mean() * 100:.4f}% 下跌占比 {(ev_dd < 0).mean() * 100:.1f}%"
    )

    # 剔除 2020 年：CL=F 在 2020 年 4 月出现负价格，对数收益序列被扭曲。
    sp20 = d[d["spike"] == 1]
    keep = sp20[sp20.index.year != 2020]
    ev_ex = keep["next_spy"]
    print(
        f"[剔除 2020 年] 飙升日保留 n={len(ev_ex)}，次日 SPY 均值 "
        f"{ev_ex.mean() * 100:.4f}% 中位数 {ev_ex.median() * 100:.4f}% "
        f"下跌占比 {(ev_ex < 0).mean() * 100:.1f}%"
    )

    # 机制检验：飙升日当天 SPY 与 XLE 是否受益（若为真实油价冲击，
    # 能源股当日应受益）；次日 XLE 是否延续。
    same = d.dropna(subset=["same_spy", "same_xle"])
    ev_same = same[same["spike"] == 1]
    nm_same = same[(same["spike"] == 0) & (same["plunge"] == 0)]
    print(
        f"[同一交易日] 飙升日当天 SPY 均值 {ev_same['same_spy'].mean() * 100:.4f}% "
        f"XLE 均值 {ev_same['same_xle'].mean() * 100:.4f}% | "
        f"正常日子 SPY {nm_same['same_spy'].mean() * 100:.4f}% "
        f"XLE {nm_same['same_xle'].mean() * 100:.4f}%"
    )
    print(
        f"[次日 XLE] 飙升日后 XLE 均值 {d[d['spike'] == 1]['next_xle'].mean() * 100:.4f}% | "
        f"正常日子 {d[(d['spike'] == 0) & (d['plunge'] == 0)]['next_xle'].mean() * 100:.4f}%"
    )

    # 最近两次飙升事件与其后次日 SPY。
    recent = d[d["spike"] == 1].tail(2)
    print("最近两次飙升事件：")
    for dt, row in recent.iterrows():
        print(
            f"  {dt.date()}：油价 {row['r_oil'] * 100:.2f}%，"
            f"次日 SPY {row['next_spy'] * 100:.2f}%"
        )

    verdict = kill_check(
        [
            {
                "name": "K1 飙升日后次日 SPY 均值 >= 0",
                "killed": ev_sp.mean() >= 0,
                "detail": f"飙升日后次日均值 {ev_sp.mean() * 100:.4f}% vs 正常日子 {nm_sp.mean() * 100:.4f}%",
            },
            {
                "name": "K2 暴跌日后次日 SPY 同样为负",
                "killed": bool(ev_pl.mean() < 0 and abs(ev_pl.mean()) >= 0.5 * abs(ev_sp.mean())),
                "detail": f"暴跌日后次日均值 {ev_pl.mean() * 100:.4f}% vs 飙升日后 {ev_sp.mean() * 100:.4f}%",
            },
            {
                "name": "K3 主检验 HAC 系数未达显著水平 (|t| < 1.96)",
                "killed": abs(res_sp["t"]) < 1.96,
                "detail": f"HAC 系数 {res_sp['coef'] * 100:.4f}% t={res_sp['t']:.2f} p={res_sp['p']:.4f}",
            },
        ]
    )
    print(verdict["summary"])


if __name__ == "__main__":
    run()
