# Chainlink 与 Binance 输入的 BTC 4 小时基线对照

Chainlink 输入为 2026-08-08 至 2026-08-22（UTC）的 BTC/USD 60 秒 TWAP OHLC 样本。对照使用相同合约、真实 Polymarket 结算、相同模型权重和相同随机样本。采样温度为 0.8，top_p 为 0.85，每模型每场保留 30 条路径。Binance OHLC 组的成交量与成交额也填 0，以对比价格输入源。另保留 Binance 原成交量与成交额的对照组。

## 开盘预测

Chainlink 只有 84 根 4 小时线。实验统一使用 48 根已收盘 4 小时线预测下一根，从 2026-08-16 至 2026-08-22 共 36 场。原 240 根 Binance 基线取同一批合约上的历史预测对照。原基线的全期 53.73%（547/1,018）是另一段样本。

三模型多数方向是未筛选口径。交易口径要求三模型同向并通过已在这批场次之前拟合的 Binance 滚动门槛。本段为 18 票、Q20 至少 −0.25 倍典型波动。Q20 使用各自数据源最近 24 小时的典型 4 小时波动标准化。每个过筛信号统一以假设价 50¢ 入场 1 份，持有到结算，收益为毛值。

## 开盘一小时后的重估

使用原 4 小时基线的同一批 16 笔入场，每次用 240 根已收盘的 1 小时线预测剩余 3 根。Mini 与 Small 每条路径相对于所用数据源的真实原场次开盘价投票。两个 OHLC 组使用同样的原始采样随机数。

15 笔有开盘 1 小时后的历史分钟成交价。本轮仅替换滚动退出估值中的 Mini、Small 新预测路径比例，沿用原始入场记录、票数、保守幅度、Binance 第一小时走势统计、上一折校准样本和原卖出参考价。最初 60 天的滚动校准按原实现，使用已结算的历史样本。重估价值低于参考卖价至少 2¢ 时模拟卖出，缺少价格时持有至结算。原 Binance 全字段的路径票数、估值、退出标记和盈亏已用历史存档核对。

## 文件

- opening_summary.csv 为开盘方向和固定入场结果，opening_model_results.csv 为逐模型方向命中率。
- opening_decisions.csv 与 checkpoint_decisions.csv 是逐场记录。
- checkpoint_summary.csv 为同一批原基线入场的开盘后一小时对照。Brier 越低表示估出的概率与实际结算越贴合。
- paths.npz 为完整路径数组，第一维按对应阶段逐场记录的顺序排列。开盘路径为 36×30×1×6，重估路径为 16×30×3×6。最后一维依次为 open、high、low、close、volume、amount。

[Chainlink 样本来源](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data)
