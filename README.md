# 异象复现工具箱 anomaly-toolkit

用**预注册杀死条件 + HAC 检验 + 安慰剂对照**，复现教科书级的市场异象。
描述性数字再好看，也要服从预设的检验——这正是本工具箱与“回测作坊”的区别。

## 已复现的 13 个案例

| # | 案例 | 市场 | 样本 | 结论 | 研报 |
|---|------|------|------|------|------|
| 01 | 波动率目标的强制去杠杆 | 沪深 300 | 2002—2026 | 活下来，但右尾驱动，不是稳定信号 | [posts/22](https://haimao.app/posts/22) |
| 02 | 月末月初效应 | SPY | 2000—2026 | 被杀死：全样本 t=0.94，2013 后归零 | [posts/27](https://haimao.app/posts/27) |
| 03 | 恒生指数“周一魔咒” | HSI | 2000—2026 | 被杀死：周一平均跌 0.036%，检验不显著 | [posts/31](https://haimao.app/posts/31) |
| 04 | 美股暴跌日，黄金避险吗 | SPY vs GLD | 2004—2026 | 被杀死：暴跌日黄金平均还跌 | [posts/45](https://haimao.app/posts/45) |
| 05 | VIX 飙升后 SPY 次日反弹吗 | SPY vs VIX | 1993—2026 | 活下来，但 p=0.034 在边缘，且反弹在盘中 | [posts/51](https://haimao.app/posts/51) |
| 06 | 沪深 300ETF 大涨大跌后下周反转吗 | 510300.SS | 2012—2026 | 被杀死：双向同时触发杀死条件，次日/换阈值/分时段均无反转 | [posts/57](https://haimao.app/posts/57) |
| 07 | 美债收益率飙升 20bp 后纳指跌得比大盘多吗 | ^TNX vs QQQ/SPY | 1999—2026 | 被杀死：飙升日纳指反而跑赢 0.64%，K1 触发 | [posts/63](https://haimao.app/posts/63) |
| 08 | 美股暴跌次日，A 股跟跌吗 | SPY vs 510300 | 2012—2026 | 活下来：次日平均跌 0.84%，HAC t=−3.26，但只是预测关联、非因果 | [posts/68](https://haimao.app/posts/68) |
| 09 | 美元单日大涨 0.5% 后，恒指次日跟跌吗 | DX-Y.NYB vs ^HSI | 2010—2026 | 活下来：次日平均跌 0.45%，HAC t=−6.51，但 2015—2019 年效应消失、剔除美股大跌日后缩水六成，机制未定 | [posts/72](https://haimao.app/posts/72) |
| 10 | 油价单日暴涨 4% 后，美股次日会跌吗 | CL=F vs SPY | 2000—2026 | 被杀死：次日平均跌 0.05%，HAC t=−0.94 不显著，当天美股反而涨 0.45% | [posts/73](https://haimao.app/posts/73) |
| 11 | 恒指创 20 日新高后次日会继续涨吗 | ^HSI | 2000—2026 | 被杀死：次日平均涨 0.07%，HAC t=1.68 不显著；去重后只剩 0.02%，462 轮独立起点说了算 | [posts/82](https://haimao.app/posts/82) |

| 12 | 恒指跳空高开超 1% 后盘中继续涨吗 | ^HSI | 2000—2026 | 被杀死：盘中均值只 +0.06%、中位数为负，Welch/去重均不显著，效应小到不能用 | [posts/87](https://haimao.app/posts/87) |
| 13 | 上证指数 RSI 跌破 30 超卖后会反弹吗 | 000001.SS | 2000—2026 | 被杀死：次日 +0.31% 显著，但超买组次日也涨、5 日涨得更多，去重后不显著，超卖并不独特 | [posts/91](https://haimao.app/posts/91) |

13 个假设，4 个活下来，9 个被杀死——框架没有被调成只产出阳性结果。

## 快速开始

```bash
pip install -r requirements.txt
# 或
pip install -e .

python examples/01_vol_target_deleveraging.py
python examples/02_turn_of_month_spy.py
python examples/03_hsi_monday.py
python examples/04_gold_hedge_crash.py
python examples/05_vix_spike_rebound.py
python examples/06_csi300_extreme_days_reversal.py
python examples/07_tnx_spike_qqq_spread.py
python examples/08_spy_crash_csi_nextday.py
python examples/09_dxy_strong_hsi_nextday.py
python examples/10_oil_spike_spy_nextday.py
python examples/11_hsi_20d_breakout_momentum.py
python examples/12_hsi_gap_up_intraday.py
python examples/13_sse_rsi_oversold_rebound.py
```

每个案例都是独立脚本：下载数据（yfinance / akshare）、按事前定义构造事件、
跑检验、输出裁决。跑通不需要你准备数据。

测试（只用合成数据，不联网）：

```bash
python tests/test_core.py
```

## 方法论：为什么是“杀死条件”而不是“显著性”

1. **事前定义**：事件窗口、检验、杀死条件在看结果之前固定，写进脚本 docstring。
2. **HAC 标准误**：收益序列自相关是常态，普通 OLS 的 t 值会虚高；统一用 Newey-West（5 阶滞后）。
3. **安慰剂对照**：每个阳性结论必须过安慰剂——平移事件窗口、或打乱哑变量，看效应是否还成立。
4. **杀死条件裁决**：任一条件触发即杀死；全部未触发才算活下来。阴性结果和阳性结果同等分量。

核心函数都在 `anomaly_toolkit/core.py`：`hac_regression`、`event_stats`、
`placebo_shift`、`permutation_placebo`、`kill_check`。要复现一个新异象，
按 `examples/` 的格式写一个脚本即可。

## 研报专栏

本工具箱配套的研报连载在宽客汇 QuantHub：

- 专栏主页：https://haimao.app/users/haimao2016
- 邀请链接：（发布前填入你的 QuantHub 邀请链接）

每篇研报都按本工具箱的方法论写：机制、硬数字、局限、质询问题。
欢迎订阅专栏，也欢迎用邀请链接注册 QuantHub、自己发一篇复现。

## 免责

本项目用于研究与教育，不构成投资建议。历史复现结果不代表未来收益；
所有案例均未扣足滑点与冲击成本（除 01 注明外），实盘前请自行做成本后检验。

## License

MIT
