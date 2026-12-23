# Windows 复跑 BTC 1H 与 4H 基线

以下命令从 Kronos 仓库根目录执行。历史对照取自[时段回测](kronos-btc-1h-4h-sessions.md)，2025-10-15 08:00 至 2026-12-18 12:00 UTC。1H 命中 350/623，4H 命中 138/230，组合命中 488/853（57.21%）。这些分母只含入场，两个周期合计有 12,797 个候选合约。模型使用公开权重，滚动校准的是筛选门槛。

## 在 Windows 上独立重建全历史基线

从仓库根目录依次执行。需要上文所述周期的 BTCUSDT 永续行情、NeoQuasar 三套权重和两套 tokenizer。以下流程不会读取 Mac 的预测、筛选门槛和入场结果，也不会修改 `nas/seed.json`。

```powershell
.\.venv\Scripts\python.exe -m scripts.download_btc_baseline
.\.venv\Scripts\python.exe -m scripts.download_btc_settlements
.\.venv\Scripts\python.exe -u -m scripts.rebuild_btc_local
.\.venv\Scripts\python.exe -u -m scripts.score_btc_local
```

1. 取 Binance BTCUSDT 永续 1H 和 4H 原生 K 线。时间范围、最新下载与旧格式文件的关系见下文。实际推理从 `data/binance_btcusdt_perp_1h.csv` 和 `data/binance_btcusdt_perp_4h.csv` 读取。
2. 按结束时间分页获取 Polymarket Gamma 的 BTC 1H 和 4H 场次。结算根据已关闭合约最终的 1/0 结果判断。按合约开盘和结束时间严格匹配，剔除同一窗口的全部重复市场。原报告对部分 1H 场次使用 Data API，本次统一取 Gamma。两次保留数量相同并不能证明所有合约和标签相同。
3. 从 2025-08-16 08:00 UTC 开始生成 11,740 个 1H 和 2,935 个 4H 原生窗口的预测。另有 1,002 个 4H 合约的开盘错开一小时，按实际合约边界从小时线重新聚合。每个窗口只取此前已收盘的 240 根，Mini、Small、Base 各 30 条路径。原生窗口随机种子 20261218，错位窗口 20261219，按各组的完整时间顺序生成随机数。温度 0.8，top_p 0.85。可用 `--threads` 调整 CPU 线程数，默认 4。
4. 以原生 Binance 实际涨跌为校准标签，每隔 30 天仅使用此前 60 天已结束的窗口重选票数和 Q20。1H 追加固定 0.20% 参考价幅度，4H 在校准期选择严格滚动 10% 档。按 Polymarket 最终方向对 15 折测试期入场评分。两个周期独立统计，合并时按入场数加权。原报告中的时段过滤和其他幅度组合另列。

原始结算响应位于 `data/raw/polymarket/btc-1h-4h-local-20251015-20261218/`。同名目录在 `data/backtest/polymarket/` 下保存标签、被排除场次及 `forecast_archive/`。每个模型每 48 个窗口写一次临时文件，校验时间戳和数组形状后改名。中断后重跑第三条命令会复用已通过检查的分块，随机数按完整序列切片。确认之前的推理进程已经结束后再恢复。第四条命令会校验所有分块，生成可读回的 WFO ZIP 和错位 NPZ，并重算报表。仅评估 4H 时可对第三条使用 `--groups 4h shifted`，对第四条使用 `--hours 4`。

结果位于 `outputs/polymarket/btc-1h-4h-local-20251015-20261218/`。

- `progress-*.json` 记录各组最近完成的模型和窗口数。`baseline.json` 在全部评分完成并通过组合核对后写入。
- `btc-1h-magnitude/` 和 `btc-4h-magnitude/` 各自保存逐场决策、门槛、校准样本数及汇总。
- `mixed/all_combinations.csv` 包含所有候选组合。固定对照使用 `fixed_0.200%` 与 `rolling_10`。
- `sessions/entries.csv` 是固定对照的逐笔入场，`sessions/summary.csv` 为分时段和分期汇总。盈亏按 50¢ 买入一份并持有至结算模拟，未扣手续费及滑点。

## 在 Windows 上运行最新一折

本机已有 Python 3.11 虚拟环境、CPU 版 PyTorch 2.8.0 和 [NAS 依赖](../nas/requirements.txt)。模型目录 `downloads/pretrained/` 包含 Mini、Small、Base 和 2k、base 两套 tokenizer，各目录的 `source.json` 记录本次下载的 NeoQuasar 版本与权重 SHA-256。

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m nas.smoke
.\.venv\Scripts\python.exe -m scripts.replay_btc_seed --end 2026-12-23T13:00:00Z
```

[回放脚本](../scripts/replay_btc_seed.py) 读取 [NAS 保存的门槛](../nas/seed.json)，从两个周期共同生效的时刻开始。截止时间是允许的最晚合约结束时间，须在这折有效期内。这里从 2026-12-09 08:00 UTC 开始，1H 固定幅度 0.20%，4H 使用严格滚动 10% 档在本折选出的约 0.3893%。不重新拟合门槛。

使用 Binance USD-M BTCUSDT 已收盘 K 线和 Polymarket Gamma 已结算的 Up/Down 合约。每场复用 NAS 的 `Models.opening` 和 `entry_reason`，用开盘前 240 根 K 线，每个模型采样 30 条路径。错位 4H 窗口使用 960 根小时线重新聚合。采样种子由 NAS 按周期和开盘时刻生成，和 Mac 原 WFO 批次的种子不同。这里模拟每场按时完成推理，未模拟盘口成交、网络延迟或宕机。

同一时间范围的原始响应缓存在 `data/raw/polymarket/btc-1h-4h-nas-20261209T080000Z-20261223T130000Z/`。结果保存在 `outputs/polymarket/` 下的同名目录。

- `forecasts.jsonl` 保留逐场路径、票数、幅度和官方结果，`gates.json` 保存使用的门槛。
- `decisions.csv` 中 `entry` 为是否入场，`hit` 为入场且命中，`reason` 解释筛选结果。
- `summary.csv` 汇总命中数及入场数。`periods.csv` 按原报告截止点划分，`original_period` 是截止前结束的合约，`after_cutoff` 是从截止时刻起开盘的合约，`crossing` 单列跨界合约。三组都计入总表。

### 2026-12-23 本机实测

基于提交 `e61e0c6` 的策略代码，用 i5-1135G7 的 4 个 CPU 线程运行。下表按命中数 / 入场数统计。

| 范围（UTC） | 候选合约 | 1H | 4H | 合计 | 命中率 |
|---|---:|---:|---:|---:|---:|
| 12 月 9 日 08:00 起，12 月 18 日 12:00 前或当时结束 | 274 | 16/29 | 11/19 | 27/48 | 56.25% |
| 12 月 18 日 12:00 起开盘，至 12 月 23 日 13:00 结束 | 151 | 4/7 | 1/7 | 5/14 | 35.71% |
| 全部，含 1 场跨界未入场的 4H 合约 | 426 | 20/36 | 12/26 | 32/62 | 51.61% |

426 场共生成 38,340 条路径。已用保存的路径复算票数、Q20、幅度和筛选结果，逐场核对开盘时可用的行情与结算方向。另取最初 5 小时独立重跑，6 场的路径和决策全部一致。截止点后只有 14 次入场，无法据此判断命中率变化是否稳定。

## 单独下载 Binance BTCUSDT 永续行情

```powershell
.\.venv\Scripts\python.exe -m scripts.download_btc_baseline
```

[下载脚本](../scripts/download_btc_baseline.py) 通过 Binance USD-M 的 `/fapi/v1/klines` 分页获取原生 1H 和 4H。原始响应保存在 `data/raw/binance/um/rest/BTCUSDT/`，再次执行会复用已经下载的完整分页。最新已收盘行情在 `data/processed/binance/usdm/`，截至 2026-12-18 12:00 UTC 的版本在其子目录 `baseline-20261218T120000Z/`。若原脚本读取的 `data/binance_btcusdt_perp_1h.csv` 或 `data/binance_btcusdt_perp_4h.csv` 不存在，会复制对应截止版到该路径。

2026-12-23 下载结果从 2019-09-08 开始。截止版 1H 共 63,787 根，4H 共 15,947 根，两个周期均连续。原评分期内 1H 有 10,300 根，含 3 根平盘，4H 有 2,575 根，含 1 根平盘。与 Windows 最新一折回放缓存的 1,300 根小时线逐项核对，OHLC、成交量和成交额均相同。截止版 1H 文件 SHA-256 与 Mac 归档记录不同，详情见 `btcusdt-baseline-coverage.json`。仅凭校验值无法确定是文件格式、时间范围还是具体行情不同。

## 从 Mac 复核原报告

两种方式任选其一。Git 忽略 `data/` 和 `outputs/`，只拉代码不会带回这些文件。以下打包命令在 Mac 仓库根目录执行。

### 只复算时段和组合统计

打包两个周期各 3 个文件，保留相对路径。

```bash
mkdir -p outputs
zip -MM outputs/btc-1h-4h-decisions-20251015-20261218.zip \
  outputs/polymarket/btc-{1,4}h-magnitude/{polymarket_decisions,summary,fixed_threshold_sweep}.csv
```

将压缩包放在 Windows 仓库的 `outputs/` 下，在 PowerShell 执行以下命令。

```powershell
Expand-Archive -LiteralPath .\outputs\btc-1h-4h-decisions-20251015-20261218.zip -DestinationPath .
.\.venv\Scripts\python.exe -m scripts.compare_btc_1h_4h_mixed
.\.venv\Scripts\python.exe -m scripts.backtest_btc_sessions
```

### 从原始预测路径重算入场

打包共 13 个输入文件。原 WFO 压缩包保持原样。原文件校验值见 [1H 说明](kronos-btc-1h-magnitude-entry.md) 和 [4H 说明](kronos-btc-4h-magnitude-entry.md)。

```bash
mkdir -p outputs
zip -MM outputs/btc-1h-4h-inputs-20251015-20261218.zip \
  data/binance_btcusdt_perp_1h.csv \
  data/backtest/polymarket/btc-1h/forecast_archive/kronos-btc-1h-wfo.zip \
  data/backtest/polymarket/btc-1h/baseline/{markets,kronos_signals_1h,direction_decisions,signal_folds}.csv \
  data/backtest/polymarket/btc-4h/forecast_archive/kronos-btc-4h-wfo.zip \
  data/backtest/polymarket/btc-4h/forecast_archive/shifted_{mini,small,base}.npz \
  data/backtest/polymarket/btc-4h/baseline/{markets,baseline_signals,entry_folds}.csv
```

将压缩包放在 Windows 仓库的 `outputs/` 下。若已通过上面的下载脚本在 `data/` 生成小时线，先将其改名保留，再解压 Mac 归档。以下命令会重建两个周期的幅度回测输出，再复算组合与时段统计。

```powershell
if (Test-Path -LiteralPath .\data\binance_btcusdt_perp_1h.csv) {
    Rename-Item -LiteralPath .\data\binance_btcusdt_perp_1h.csv -NewName binance_btcusdt_perp_1h.before-import.csv -ErrorAction Stop
}
Expand-Archive -LiteralPath .\outputs\btc-1h-4h-inputs-20251015-20261218.zip -DestinationPath . -ErrorAction Stop
.\.venv\Scripts\python.exe -m scripts.backtest_btc_1h_magnitude
.\.venv\Scripts\python.exe -m scripts.backtest_btc_4h_magnitude
.\.venv\Scripts\python.exe -m scripts.compare_btc_1h_4h_mixed
.\.venv\Scripts\python.exe -m scripts.backtest_btc_sessions
```
