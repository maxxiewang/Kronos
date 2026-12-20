# Chainlink BTC/USD K 线与 Binance 时间网格对齐

数据是 **2026-08-08 00:00 至 2026-08-22 00:00 UTC** 的 Chainlink BTC/USD 60 秒 TWAP 样本，包含 336 根 1 小时线及 84 根 4 小时线。开盘时间、收盘边界、可用时间及 CSV 列顺序与对应 Binance 文件一致。OHLC 全部来自 Chainlink。

- 1 小时线采用该小时内、在该小时结束前已被采集收到的报价。开收依报价观测时间确定，高低用该小时最高和最低报价，重复观测采用该小时内最后收到的版本。
- 4 小时线由四根连续且已结束的 1 小时 K 线合成。小时表可以按 Polymarket 真实场次边界聚合错开的 4 小时窗口。
- 价格来自 TWAP 报价流。为满足 Kronos 的 OHLC 输入格式，volume 和 amount 填 0，trade_count 留空。时间字段沿用 Binance CSV 的窗口约定。报价记录数的校验见 coverage.json。
- 原 Polymarket 回测统计区间为 2025-10-15 08:00 至 2026-12-18 09:00 UTC。复跑 60 天滚动校准及 240 根 4 小时线输入需要从 2025-07-07 08:00 UTC 开始的连续行情。这份数据包仅覆盖上面的 14 天样本。

使用 PMData 发布的 Chainlink BTC/USD TWAP 数据，按 CC BY 4.0 授权，已重新聚合和转换格式。源修订号记录在 coverage.json。 [PMData](https://pmdata.dev) · [原数据集](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## 工程路径

- 生成脚本在 `scripts/prepare_chainlink_sample.py`。
- 下载阶段的临时分片在 `data/raw/chainlink/`。
- 对齐后的 CSV 和覆盖报告在 `data/processed/chainlink/twap60/sample/`。
- 可下载压缩包在 `outputs/chainlink/`。

用已安装 DuckDB 的工程虚拟环境执行 `.venv/bin/python scripts/prepare_chainlink_sample.py`。
