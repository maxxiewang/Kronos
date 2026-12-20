# BTC 4 小时 240 根 K 线输入对照

比较 Binance BTCUSDT 永续 OHLC 与 Chainlink BTC/USD 60 秒 TWAP OHLC。两组都使用每场开盘前的 240 根已收盘 4 小时 K 线，预测下一根。Mini、Small、Base 各保留 30 条路径，采样温度 0.8，top_p 0.85。对同一场使用相同模型权重、随机数、入场门槛和 Polymarket 官方结算结果。成交量和成交额在两组都填 0。

## 行情覆盖

Chainlink 历史由 2026 年 9 月 7 日起的 CandleFetcher 预存数据，与 11 月 30 日起的 Polymarket 网站历史接口接续。两段均为 BTC/USD 60 秒 TWAP 的 5 分钟 OHLC。重叠处逐项核对，档案末根采用同接口后来返回的收盘版本，详情见 input_coverage.json。

建线时按每场真实 UTC 开盘时刻对齐。两组使用已收盘的 1 小时线聚合 4 小时线，夏令时结束后的错开时间也按场次对齐。行情里的空档不插值。早于这段历史以及首 40 天预热期的场次无完整 Chainlink 输入。

抽查 **2026-09-08** 的独立逐秒档案时，5 分钟开盘价 288 根中有 286 根完全一致至 0.00001 美元。网站 K 线的高低价是该接口提供的 OHLC，部分极值与逐秒重建有差异。本实验测量这个 Chainlink 行情口径。

## 评分

- 先比较三模型多数方向在全部配对场次的命中率。
- 筛选组要求三模型同向，再采用原 Binance 基线里每个测试段已选好的票数和 Q20 门槛。两组各自按此前 24 小时实际波动计算 Q20 的尺度。每次入场假设以 50¢ 买 1 份并持有到结算，收益为毛值。
- 参考列另列原 Binance 240 根、含成交量的历史结果，仅取同一批场次。
- paired_metrics.json 汇总两组互有胜负的场次、入场重叠和毛盈亏差。按 7 天区段重抽样计算探索性区间。
- paths.npz 为两组逐模型的原始路径，第一维按 opening_decisions.csv 的顺序排列。每条只有下一根 4 小时的预测，最后一维依次为开、高、低、收、成交量、成交额。

原始下载位于 `data/raw/chainlink/`，对齐数据位于 `data/processed/chainlink/twap60/history/`。脚本运行顺序为 `.venv/bin/python -m scripts.prepare_chainlink_history` 和 `.venv/bin/python -m scripts.compare_chainlink_240`。原有行情归档和已验证的尾段页保存在项目中。网站接口的免费回查窗口会随当前日期移动。

[5 分钟行情归档](https://huggingface.co/datasets/MostafaRoohy/Project_CandleFetcher) · [Polymarket 网站 K 线请求说明](https://huggingface.co/datasets/MostafaRoohy/Project_CandleFetcher/blob/main/doc/POLYMARKET.md) · [9 月 8 日逐秒校验样本](https://huggingface.co/datasets/Ligengxin96/polymarket-predict-fun-tick-data/tree/36009edcc5c9049aaaca007dff35d8e6be4b3787)
