"""案例 09：美元单日大涨 0.5% 后，恒指次日真的跟跌吗？（2010—2026）

教科书直觉：港元盯住美元，美元走强伴随资金外流与风险偏好回落，
恒指理应跟跌。本案例检验这条联系汇率制下最常被复述的逻辑。
数据：Yahoo Finance 日度调整后收盘价，DX-Y.NYB（ICE 美元指数）、
^HSI（恒生指数），另用 SPY 做“剔除美股大跌日”子样本。
样本为 DXY 与 ^HSI 对齐后共 4231 个美元指数交易日，
2010 年 1 月—2026 年 10 月。收益均为对数收益。
时序定义（检验前固定，关键细节）：港股收盘在美股交易时段结束之前，
因此某美元指数交易日 t 收盘时的信息，恒指最早只能在下一个港股交易日
反应。本文的“次日”严格定义为：日历日期严格晚于 t 的第一个 ^HSI 交易日。
例如美元周五大涨，对应的是下周一的恒指。
事前定义：
  强美元日：DXY 对数收益 >= +0.5%（DXY 日收益标准差 0.44%，+0.5%
      约等于 1.13 个标准差，不是极端尾部）；
  弱美元日（安慰剂对照）：DXY 对数收益 <= -0.5%。
  检验：次日 ^HSI 收益对强美元日哑变量回归，Newey-West（5 阶滞后）标准误。
预注册杀死条件（原假设：强美元日后次日恒指为负，且低于正常日子）：
  K1：强美元日后次日恒指均值 >= 0，则原假设被否决；
  K2（安慰剂）：弱美元日后次日恒指同样为负，且幅度不小于强美元日后
      跌幅的一半，则“次日跟跌”不是强美元特有的效应，原假设的表述被否决。
原文结论（2026-10-30 报告快照，n=4231，强美元日 479 天）：K1、K2 均未触发，
原假设活下来，但只是预测关联、机制未定。强美元日后次日恒指均值
-0.4463%（中位数 -0.3915%，下跌 63.7%），正常日子 +0.0171%；HAC 系数
-0.5069%，t=-6.51，p<0.001；Welch t=-5.94，p≈2.8e-9。安慰剂弱美元日 n=458，
次日恒指均值 +0.3730%（中位数 +0.2213%，下跌 39.3%），HAC 系数 +0.4147%，
t=5.26，p<0.001，符号与强美元日相反。连续回归：次日恒指收益对 DXY 当日
收益的斜率为 -0.5387，t=-8.86，相关系数 -0.176。涨得越猛跟跌越多：
+0.5% 至 +0.75%（n=283）-0.3087%，+0.75% 至 +1.0%（n=116）-0.5915%，
>=+1.0%（n=80）-0.7223%，下跌占比升至 70.0%。分时段看效应并不稳定：
2010—2014 年（n=150）-0.7664%，2015—2019 年（n=134）-0.0382%，几乎归零，
2020—2026 年（n=195）-0.4804%。5 日累计：强美元日后 -0.4211%，正常日子
+0.0264%，一周内没有快速反转。去重后（479 天映射到 478 个不同次日，
只计第一次）均值 -0.4475%，下跌占比 63.8%，结论不变。剔除美股大跌日后
效应缩水近六成：479 个强美元日中 121 天（25.3%）当天 SPY 对数收益低于
-1%；只保留 SPY 当日跌幅不超过 1% 的 358 天时，次日恒指均值 -0.1865%
（中位数 -0.2030%，下跌占比 58.1%），Welch t=-2.65，p≈0.008——仍显著
为负，但幅度只剩原来的 42%。同一交易日 sanity check：强美元日当天的
恒指（时序上不可能反应当晚美元收盘）均值已为 -0.3061%，正常日子
+0.0110%——DXY 是近 24 小时连续交易的品种，日度收盘价是任意时点的
快照，时序分离不如第 8 篇的美股—A 股检验干净。
注：之后重跑会延长样本，数字会小幅移动；docstring 中的数字以研报为准。
研报：https://haimao.app/posts/72
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from anomaly_toolkit import download_close, hac_regression, kill_check, log_returns


def map_next_day(dxy_index, hsi_index):
    """对每个 DXY 交易日，返回日历日期严格晚于它的第一个 ^HSI 交易日位置。

    纯函数，不联网。返回与 dxy_index 等长的整数数组，-1 表示其后没有
    ^HSI 交易日（样本末尾）。
    """
    dxy_vals = np.asarray(dxy_index.values)
    hsi_vals = np.asarray(hsi_index.values)
    pos = np.searchsorted(hsi_vals, dxy_vals, side="right")
    pos = np.where(pos < len(hsi_vals), pos, -1)
    return pos


def make_frame(dxy_close, hsi_close):
    """由 DXY 与 ^HSI 的收盘价构造检验用数据框（纯函数，不联网）。

    每行是一个 DXY 交易日 t：r_dxy 为 t 当天收益，next_hsi 为 t 之后第一个
    ^HSI 交易日的收益，same_hsi 为 t 当天（若为 ^HSI 交易日）的收益。
    """
    r_dxy = log_returns(dxy_close)
    r_hsi = log_returns(hsi_close)
    pos = map_next_day(r_dxy.index, r_hsi.index)
    valid = pos >= 0
    next_hsi = pd.Series(np.nan, index=r_dxy.index, dtype=float)
    next_hsi.iloc[np.where(valid)[0]] = r_hsi.values[pos[valid]]
    d = pd.DataFrame({"r_dxy": r_dxy, "next_hsi": next_hsi})
    d["same_hsi"] = r_hsi.reindex(d.index)
    d = d.dropna(subset=["next_hsi"])
    d["strong"] = (d["r_dxy"] >= 0.005).astype(float)
    d["weak"] = (d["r_dxy"] <= -0.005).astype(float)
    return d, r_hsi


def _report(d, col, label):
    """事件组 vs “正常日子”（既非强美元日也非弱美元日的中间日子）。

    报告中的“正常日子”就是中间日子：若把弱美元日也算进对照组，
    对照组均值会被弱美元日后 +0.37% 的次日恒指拉高（+0.0610%），
    与报告的 +0.0171% 对不上。HAC 回归仍在全样本上跑，与报告一致。
    """
    ev = d[d[col] == 1]["next_hsi"]
    nm = d[(d["strong"] == 0) & (d["weak"] == 0)]["next_hsi"]
    res = hac_regression(d["next_hsi"], d[col])
    t, p = stats.ttest_ind(ev, nm, equal_var=False)
    print(
        f"[{label}] 事件 {len(ev)} 天（{len(ev) / len(d) * 100:.2f}%）| "
        f"次日恒指均值 {ev.mean() * 100:.4f}% 中位数 {ev.median() * 100:.4f}% "
        f"下跌占比 {(ev < 0).mean() * 100:.1f}%"
    )
    print(
        f"  正常日子次日均值 {nm.mean() * 100:.4f}% | "
        f"HAC 系数={res['coef'] * 100:.4f}% t={res['t']:.2f} p={res['p']:.4f} | "
        f"Welch t={t:.2f} p={p:.4f}"
    )
    return ev, nm, res


def run():
    dxy = download_close("DX-Y.NYB", "2010-01-01", "2026-11-01")
    hsi = download_close("^HSI", "2010-01-01", "2026-11-01")
    spy = download_close("SPY", "2010-01-01", "2026-11-01")
    d, r_hsi = make_frame(dxy, hsi)
    print(f"样本：{d.index[0].date()} ~ {d.index[-1].date()}，n={len(d)}")

    ev_st, nm_st, _ = _report(d, "strong", "强美元日 (>=+0.5%)")
    ev_wk, nm_wk, _ = _report(d, "weak", "弱美元日 (<=-0.5%，安慰剂)")

    # 连续回归：次日恒指收益对 DXY 当日收益的斜率。
    res_c = hac_regression(d["next_hsi"], d["r_dxy"])
    corr = d["next_hsi"].corr(d["r_dxy"])
    print(
        f"[连续回归] 斜率={res_c['coef']:.4f} t={res_c['t']:.2f} "
        f"p={res_c['p']:.4f} | 相关系数={corr:.4f}"
    )

    # 严重程度分层：涨得越猛，次日跟跌是否单调递增；弱美元一侧是否对称。
    for lbl, mask in [
        ("+0.5% 至 +0.75%", (d["r_dxy"] >= 0.005) & (d["r_dxy"] < 0.0075)),
        ("+0.75% 至 +1.0%", (d["r_dxy"] >= 0.0075) & (d["r_dxy"] < 0.01)),
        (">= +1.0%", d["r_dxy"] >= 0.01),
    ]:
        ev = d[mask]["next_hsi"]
        print(f"  {lbl}：n={len(ev)} 次日恒指均值 {ev.mean() * 100:.4f}%")
    for lbl, mask in [
        ("-0.5% 至 -0.75%", (d["r_dxy"] <= -0.005) & (d["r_dxy"] > -0.0075)),
        ("-0.75% 至 -1.0%", (d["r_dxy"] <= -0.0075) & (d["r_dxy"] > -0.01)),
        ("<= -1.0%", d["r_dxy"] <= -0.01),
    ]:
        ev = d[mask]["next_hsi"]
        print(f"  {lbl}：n={len(ev)} 次日恒指均值 {ev.mean() * 100:.4f}%")

    # 分时段：三段符号是否一致（2015—2019 年是报告指出的反证）。
    for lbl, sub in [
        ("2010-2014", d.loc[:"2014-12-31"]),
        ("2015-2019", d.loc["2015-01-01":"2019-12-31"]),
        ("2020-2026", d.loc["2020-01-01":]),
    ]:
        ev = sub[sub["strong"] == 1]["next_hsi"]
        wk = sub[sub["weak"] == 1]["next_hsi"]
        print(
            f"  {lbl}：强美元日 n={len(ev)} 次日恒指均值 {ev.mean() * 100:.4f}% | "
            f"弱美元日 n={len(wk)} 次日均值 {wk.mean() * 100:.4f}%"
        )

    # 5 日累计：强美元日后 5 个港股交易日累计收益 vs 正常日子。
    pos = map_next_day(d.index, r_hsi.index)
    fwd5 = pd.Series(np.nan, index=d.index, dtype=float)
    for i, p in enumerate(pos):
        if 0 <= p and p + 5 <= len(r_hsi):
            fwd5.iloc[i] = r_hsi.values[p : p + 5].sum()
    dd5 = pd.DataFrame(
        {"strong": d["strong"], "weak": d["weak"], "fwd5": fwd5}
    ).dropna()
    ev5 = dd5[dd5["strong"] == 1]["fwd5"]
    nm5 = dd5[(dd5["strong"] == 0) & (dd5["weak"] == 0)]["fwd5"]
    print(
        f"[5 日累计] 强美元日后 n={len(ev5)} 均值 {ev5.mean() * 100:.4f}% | "
        f"正常日子 {nm5.mean() * 100:.4f}%"
    )

    # 去重：同一恒指交易日被多个强美元日映射时只计第一次。
    # 注意：先筛出强美元日再去重——若对全样本去重，强美元日会因其映射的次日
    # 已被更早的非强美元日占用而被误删（案例 08 的教训）。
    pos_all = map_next_day(d.index, r_hsi.index)
    nxt_dates = pd.Series(
        np.where(pos_all >= 0, r_hsi.index.values[np.maximum(pos_all, 0)], pd.NaT),
        index=d.index,
    )
    st = d[d["strong"] == 1].assign(nxt=pd.to_datetime(nxt_dates))
    dedup = st.drop_duplicates(subset=["nxt"], keep="first")
    ev_dd = dedup["next_hsi"]
    print(
        f"[去重] 强美元日映射到 {dedup['nxt'].nunique()} 个不同次日，"
        f"均值 {ev_dd.mean() * 100:.4f}% 下跌占比 {(ev_dd < 0).mean() * 100:.1f}%"
    )

    # 剔除美股大跌日：只保留 SPY 当日对数收益 > -1% 的强美元日。
    # SPY 在个别 DXY 交易日无行情（如美股休市），该日无法判定为大跌日，
    # 按“非大跌日”保留并在计数中明示。
    r_spy = log_returns(spy).reindex(d.index)
    d = d.assign(r_spy=r_spy)
    st_days = d[d["strong"] == 1]
    spy_crash = st_days["r_spy"] <= -0.01
    n_crash = int(spy_crash.sum())
    n_nospy = int(st_days["r_spy"].isna().sum())
    keep = st_days[~spy_crash]
    ev_ex = keep["next_hsi"]
    t_ex, p_ex = stats.ttest_ind(ev_ex, nm_st, equal_var=False)
    print(
        f"[剔除美股大跌日] 强美元日 {len(st_days)} 天中 SPY 当日跌超 1% 者 "
        f"{n_crash} 天（{n_crash / len(st_days) * 100:.1f}%），无 SPY 行情者 "
        f"{n_nospy} 天；保留 n={len(ev_ex)}，次日恒指均值 "
        f"{ev_ex.mean() * 100:.4f}% 中位数 {ev_ex.median() * 100:.4f}% "
        f"下跌占比 {(ev_ex < 0).mean() * 100:.1f}% | Welch t={t_ex:.2f} p={p_ex:.4f}"
    )

    # 同一交易日 sanity check：强美元日当天的恒指（不可能反应当晚美元收盘）。
    same = d.dropna(subset=["same_hsi"])
    ev_same = same[same["strong"] == 1]["same_hsi"]
    nm_same = same[(same["strong"] == 0) & (same["weak"] == 0)]["same_hsi"]
    print(
        f"[同一交易日] 强美元日当天恒指均值 {ev_same.mean() * 100:.4f}% | "
        f"正常日子 {nm_same.mean() * 100:.4f}%"
    )

    # 反例：美元涨得最猛的 3 天与其后次日恒指。
    top = d[d["strong"] == 1].nlargest(3, "r_dxy")
    print("美元涨得最猛的 3 天与其后次日恒指：")
    for dt, row in top.iterrows():
        print(
            f"  {dt.date()}：DXY {row['r_dxy'] * 100:.2f}%，"
            f"次日恒指 {row['next_hsi'] * 100:.2f}%"
        )

    verdict = kill_check(
        [
            {
                "name": "K1 强美元日后次日恒指均值 >= 0",
                "killed": ev_st.mean() >= 0,
                "detail": f"强美元日后次日均值 {ev_st.mean() * 100:.4f}% vs 正常日子 {nm_st.mean() * 100:.4f}%",
            },
            {
                "name": "K2 弱美元日后次日恒指同样为负",
                "killed": bool(ev_wk.mean() < 0 and abs(ev_wk.mean()) >= 0.5 * abs(ev_st.mean())),
                "detail": f"弱美元日后次日均值 {ev_wk.mean() * 100:.4f}% vs 强美元日后 {ev_st.mean() * 100:.4f}%",
            },
        ]
    )
    print(verdict["summary"])


if __name__ == "__main__":
    run()
