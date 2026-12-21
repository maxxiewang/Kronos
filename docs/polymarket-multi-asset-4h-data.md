# Polymarket 七币种 4 小时回测数据

下载快照截至 2026-12-20 14:00 UTC，场次截至 13:00 UTC 已结束的市场。数据保存在工程内。

## 数据覆盖

| 币种 | Binance 永续 1h 首日 | Polymarket 首场开盘（UTC） | 首笔场内成交所在分钟（UTC） | 全部场次 | 有成交场次 | 成交分钟行 |
|---|---|---|---|---:|---:|---:|
| BTC | 2019-09-08 | 2025-10-15 08:00 | 2025-10-15 08:15 | 2,550 | 2,550 | 312,783 |
| ETH | 2020-01-01 | 2025-10-15 08:00 | 2025-10-15 08:27 | 2,577 | 2,577 | 165,904 |
| SOL | 2020-09-14 | 2025-10-28 04:00 | 2025-10-28 09:58 | 2,499 | 2,497 | 99,341 |
| DOGE | 2020-07-10 | 2026-03-13 16:00 | 2026-03-14 23:54 | 1,690 | 1,680 | 20,188 |
| XRP | 2020-01-06 | 2025-10-28 08:00 | 2025-10-28 08:14 | 2,498 | 2,496 | 86,230 |
| BNB | 2020-02-10 | 2026-03-13 16:00 | 2026-03-14 23:54 | 1,690 | 1,675 | 21,745 |
| HYPE | 2025-05-30 | 2026-03-13 16:00 | 2026-03-14 23:57 | 1,690 | 1,610 | 8,269 |
| 合计 | | | | 15,194 | 15,085 | 714,460 |

其中 15,193 场有官方二元结算标签。BNB 的 `bnb-updown-4h-1785931200` 在读取时仍显示未关闭、Up/Down 均为 0.5，保留空标签。逐笔成交合计 2,283,934 笔（BTC 复用既有档案并补新场次）。官方 1 分钟价格 80,447 行，BTC 既有档案起点为 2026-12-10 15:00 UTC，其他币种为 2026-12-12 15:00 UTC。

## 文件目录

- `data/processed/binance/usdm/` — 7 个币种各 1h、4h 永续 K 线，共 14 个 CSV。字段包含 OHLC、成交量、成交额、开盘毫秒、收盘毫秒、可用时间及成交笔数。1h 结束时间均为 2026-12-20 14:00 UTC，原生 4h 为 12:00 UTC。已核对时间连续性。
- `data/processed/chainlink/twap60/multi-asset/` — 7 个币种各 15m、1h、4h 的 Chainlink 60 秒 TWAP OHLC CSV。各自从 2026-09-07 00:00 UTC 起，结束时间与 Binance 同周期一致。每币种 2,510 根 1h、627 根 4h、10,040 根 15m。成交量、成交额填零。15m 数据源为 CandleFetcher 归档与 Polymarket 网站接口，通过同源 5m 数据修复不完整的 15m 区间。原 SOL 5m 首轮文件是辅助产物，连续性以最终 15m、1h、4h 文件为准。BTC 原 5m 聚合基线文件仍保留原路径。
- `data/processed/polymarket/crypto-4h/{币种小写}/` — `markets.csv`（场次、结算与两侧 token ID）、`official_prices_1m.csv.gz`（官方分钟价）、`trade_bars_1m.csv.gz`（逐笔成交聚合的分钟 OHLC、笔数、份额及美元金额）、`coverage.json`（覆盖统计）。压缩 CSV 可直接用 pandas 读取。时间字段采用 UTC，成交分钟可用时间为该分钟结束，缺成交保留空价格。价格均为 0–1 美元。使用 `market_slug` 连接价格与结算。
- 各数据目录顶层 `coverage.json` 记录下载和校验结果，原始归档、分页缓存保存在 `data/raw/` 或对应分批目录下。

## 一小时后的退出条件

按回测基线的第 61–65 分钟成交窗口统计（全部场次，尚未应用模型方向筛选）。

| 币种 | 至少一侧有成交 | Up 和 Down 都有成交 |
|---|---:|---:|
| BTC | 2,271 | 1,685 |
| ETH | 1,594 | 711 |
| SOL | 1,031 | 321 |
| DOGE | 244 | 42 |
| XRP | 898 | 247 |
| BNB | 248 | 30 |
| HYPE | 102 | 11 |

第一列任意一侧有价，第二列两侧分别至少有一次成交，无需同时在同一分钟。实际退出依据所持方向的成交价。对没有该方向成交的场次按基线持有到结算。历史分钟聚合仅使用市场窗口内成交，V2 默认 taker-only 且最小成交量为 0.01 份。若成交时间戳同秒，使用接口返回顺序确定相对开收。

## 来源与复跑

- Binance USDⓈ-M 永续公开月度、日度归档，近期尾段使用 Binance Futures REST。参见 [Binance Public Data](https://github.com/binance/binance-public-data)。
- Polymarket 场次使用 [Gamma Events](https://docs.polymarket.com/api-reference/events/list-events-keyset-pagination)，价格使用 [Data API v2 price history](https://docs.polymarket.com/api-reference/markets/get-a-tokens-price-history)；成交使用 [Data API v2 trades](https://docs.polymarket.com/api-reference/feeds/list-trades)。
- Chainlink TWAP 来源 [CandleFetcher 归档](https://huggingface.co/datasets/MostafaRoohy/Project_CandleFetcher) 及 Polymarket 网站的 `/api/chainlink-candles`。归档 revision 见 `coverage.json`。

```sh
.venv/bin/python -m scripts.prepare_multi_asset_klines binance
.venv/bin/python -m scripts.prepare_multi_asset_klines chainlink --until 2026-12-20T14:00:00Z
.venv/bin/python -m scripts.download_polymarket_4h_data --until 2026-12-20T14:00:00Z
```

再次下载时可指定新的 UTC 截止时间。已完成批次有本地缓存，旧官方分钟价格会随之前的导出保留。
