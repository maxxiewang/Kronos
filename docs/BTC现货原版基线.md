# BTC/USDT 现货原版基线

当前只运行币安 BTCUSDT 现货。输入为 15 分钟或 1 小时 K 线，目标为预测时刻之后 1 小时和 4 小时的收盘价方向。历史合约、盘口和结算脚本与这套流程相互独立。

## 依赖和版本

- 本仓库的 `model/` 与本地 `downloads/pretrained/Kronos-base/`、`downloads/pretrained/Kronos-Tokenizer-base/` 配套。权重对应 [NeoQuasar/Kronos-base](https://huggingface.co/NeoQuasar/Kronos-base/tree/2b554741eca47781b64468546e77fef3e85130e6) 和 [NeoQuasar/Kronos-Tokenizer-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base/tree/0e0117387f39004a9016484a186a908917e22426)。[Kronos 作者答复](https://github.com/shiyu-coder/Kronos/issues/117)说明训练至 2024 年 2 月，验证至 5 月。
- [KiT 官方仓库](https://github.com/Luciferbobo/KiT/tree/a9657a95977086afab7ded1291c43d6ae1f70fda) 的源码、配置、测试和文档随工程放在 [third_party/KiT](../third_party/KiT/)，保留原版 [AGPL-3.0 许可证](../third_party/KiT/LICENSE)。省略了 `assets/` 和 `results/`，原版说明中的图片可在上游查看。权重、行情与生成结果由 Git 忽略。适配代码放在 `scripts/spot_predictors.py`。
- [KiT 模型卡](https://huggingface.co/Lucifer744/KiT_model/tree/ec3f25574491d0340fdb57873ae8c0c2c11d141d)中选择含加密货币的 `step_market_284M`，训练截至 2025-12-31。使用同一目录下的 EMA 权重、归一化统计量、BTCUSDT 标识 3923。另一组带 `train260410` 后缀的权重只适用于 A 股。
- 两模型共用 Python 3.11、PyTorch 2.8、pandas 2.2 和 NumPy 1.26。脚本直接传 DataFrame，本流程无需安装 KiT 示例的 A 股行情包。换机器时需项目依赖、PyTorch 2.4 以上和上述两个 Kronos 模型目录。`setup_kit.py` 在本地核对 `kit_v1` 源码，仅下载缺失的 KiT 权重和元数据，无需单独克隆仓库。

## 在仓库根目录运行

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py scripts/setup_kit.py
& $py scripts/prepare_spot_baseline.py --first 2026-10 --last 2026-11
& $py -m unittest discover -s tests -p test_btc_spot.py -v
& $py scripts/backtest_btc_spot.py --windows native --paths 2
```

最后一行只检查 2026-11-01 00:00 UTC 一个时点，两个模型各用两种输入和两条路径。两条路径的上涨频率只有 0、0.5 和 1 三种值，不适合评价置信度或校准。

本机已核对 2026 年 10 至 11 月的 87,840 根分钟线，聚合得到 5,856 根 15 分钟线、1,464 根小时线。11 月按 4 小时间隔生成的 [360 条目标](../data/backtest/binance/spot/BTCUSDT_20261101T00_20261201T00_s4h/targets.csv) 已逐条核对两种粒度的起止价。数据和结果是本地生成文件，其他机器上需要重新运行。

本机 i5-1135G7，4 个 PyTorch 线程，FP32，每次采 2 条路径，KiT 用 32 步 Euler。[这次联调](../outputs/binance/spot/BTCUSDT_20261101T00_20261101T04_s4h_0ef70bf76013/forecasts.csv) 的单时点推理耗时如下，不含权重加载。

| 模型 | 小时线 | 15 分钟线 |
| --- | ---: | ---: |
| Kronos-base | 6.1 秒 | 26.3 秒 |
| KiT-L | 115.8 秒 | 234.8 秒 |

## 第一轮正式基线

先做 BTCUSDT 小时线。2026-11-01 00:00 至 11-30 20:00 UTC，每 4 小时一个预测时点。两模型使用各自的官方窗口，种子 42，每个时点采样 16 条路径，KiT 使用 32 步 Euler。固定高置信度阈值 0.70，即至少 12 条路径方向相同。使用同一批路径的第 1 和第 4 根收盘价评分。本轮共 180 个时点、360 次模型推理、720 行评分。11 月作为首次基线评估段，后续调参需另留未使用的测试段。

本次[运行目录](../outputs/binance/spot/BTCUSDT_20261101T00_20261201T00_s4h_3e08aa98a502/)有以下文件。

- `progress.json` 记录当前任务、进程号、已完成推理数和已配对时点数。每个时点推理结束后更新。判断进程是否仍在运行时可用 `Get-Process -Id (Get-Content "$out/progress.json" -Raw | ConvertFrom-Json).pid` 核对。
- `references.csv` 为整月参照。1 小时趋势延续命中 92/180，4 小时命中 77/180。固定概率 0.5 的 Brier 分数为 0.25。
- `cases/` 保存预测收盘价路径、耗时和评分，`forecasts.csv` 包含已跑完的记录。每 6 个时点切换模型，`summary.csv` 和 `calibration.csv` 从第一个配对完成的时点开始生成，只统计两边都已跑完的样本。中途比较趋势时应使用汇总表中的同样本趋势命中率。若 CSV 被占用，脚本另写 `*.latest.csv`。

从仓库根目录运行以下命令可暂停或续跑。暂停在当前推理完成后生效，机器重启后需手动续跑。相同任务有进程锁，已完成的逐场文件会被复用。

```powershell
$out = "outputs/binance/spot/BTCUSDT_20261101T00_20261201T00_s4h_3e08aa98a502"
Get-Content "$out/progress.json"
# 需要暂停时单独执行下一行
New-Item -ItemType File -Path "$out/PAUSE"
```

```powershell
$py = ".\.venv\Scripts\python.exe"
$out = "outputs/binance/spot/BTCUSDT_20261101T00_20261201T00_s4h_3e08aa98a502"
if (Test-Path "$out/PAUSE") { Remove-Item -LiteralPath "$out/PAUSE" }
& $py scripts/backtest_btc_spot.py --start 2026-11-01 --end 2026-12-01 --stride 4 --scales 1h --windows native --paths 16 --steps 32 --device cpu
```

## 小样本对照与复核

在 Apple M2、macOS 14.4.1 上可用以下配置做快速对照。此次系统上的 PyTorch 2.16 加载 Metal 着色器失败，改用隔离目录中的 PyTorch 2.8.0。已能使用 MPS 的环境可以直接从准备数据开始。脚本只使用原模型和原始权重。

```bash
py=.venv/bin/python
mkdir -p data/raw/torch-temp
TMPDIR="$PWD/data/raw/torch-temp" "$py" -m pip install --no-cache-dir --no-deps --target .venv/torch28 torch==2.8.0
export PYTHONPATH="$PWD/.venv/torch28${PYTHONPATH:+:$PYTHONPATH}"

"$py" scripts/setup_kit.py
"$py" scripts/prepare_spot_baseline.py --first 2026-10 --last 2026-11
"$py" scripts/backtest_btc_spot.py --device mps --scales 1h --paths 8 --steps 8 --stride 25 --end 2026-12-01
```

从 11 月 1 日 00 时 UTC 开始，每隔 25 小时取一次，最后一个时点在 11 月 30 日 04 时 UTC。29 个时点覆盖全部 UTC 小时，未来 4 小时的标签互不重叠。每个时点同时评估 1 小时和 4 小时，两个期限共享同一组路径。KiT 仍完整生成 20 根小时线，只将积分步数降到 8。每个模型采样 8 条路径，上涨概率的最小间隔是 12.5 个百分点。阈值 0.70 对应至少 6 条路径同向。此结果只用于初筛，不能代替上面的整月基线。

在回测完成后，把命令最后的路径换成回测输出的运行目录。该脚本也可用于整月基线，复核时不需要再次加载模型。

```bash
.venv/bin/python scripts/compare_spot_hourly.py outputs/binance/spot/BTCUSDT_20261101T00_20261201T00_s25h_f0e99e7aa63f
```

- `hourly_scores.csv` 根据行情和保存的路径复算 1 小时、4 小时结果。只读取两模型的原生小时线配置，逐场核对输入文件摘要、预测标签、方向和随机种子。同一场的两个期限共享一次推理耗时。
- `hourly_metrics.csv` 对照恒涨、恒跌、趋势延续和沿用最新价格。Brier 分数是上涨概率与实际涨跌标签的均方误差，固定报 50% 得 0.25。金额误差单位为 USDT。幅度和波动率误差以基点计，1 基点等于 0.01%。4 小时波动率按每条路径 4 个小时对数收益的样本标准差取平均，再与真实路径的标准差比较。历史对照用过去 24 个小时对数收益的样本标准差。1 小时只有一个收益，波动率留空。
- `hourly_pairs.csv` 按期限统计同时命中、同时失误和仅一方命中。双侧精确 McNemar 检验只用两边出现分歧的时点。市场可能存在时间相关性，检验结果仅供参考。

## 后续对照

下列命令用于单独追加 15 分钟输入和相同历史窗口实验，本轮未启动。

```powershell
& $py scripts/backtest_btc_spot.py --start 2026-11-01 --end 2026-12-01 --stride 4 --scales 15m --windows native --paths 16
& $py scripts/backtest_btc_spot.py --start 2026-11-01 --end 2026-12-01 --stride 4 --windows 128 256 512 --paths 16
```

`--start` 为第一个预测时刻，`--end` 为允许使用的最晚目标时刻，均按 UTC。默认每 4 小时预测一次，整月每种配置共 180 个时点。1 小时目标也仅取这些时点。改用 `--stride 1` 时 4 小时目标会重叠。可用 `--scales 1h` 或 `--models kit` 单独验证。相同参数、数据和推理脚本再次运行时复用已完成的逐场记录。

## 数据和评分

1. [Binance 历史现货月包](https://github.com/binance/binance-public-data)和 SHA-256 校验文件存入 `data/raw/binance/spot/1m/BTCUSDT/`。2025 年起以微秒解析时间。拒绝重复、缺失、非完整月份或无效 OHLCV。聚合文件放在 `data/processed/binance/spot/`，成交量为 BTC 数量，成交额为 USDT 金额。
2. 所有时间按 UTC 收盘边界标记。例如 00:00 预测仅看到截至前一日 23:59 的分钟线。两种粒度的整点收盘价必须完全一致。共享标签写入 `data/backtest/binance/spot/`。2026 年 10 月提供前置历史，11 月用于首次评估。若据此选择参数，应另留更晚、未参与选择的测试段。
3. `native` 下 Kronos-base 取 512 根输入，温度 1、top-p 0.9，每条路径独立保留。KiT 按[官方窗口](https://github.com/Luciferbobo/KiT/blob/a9657a95977086afab7ded1291c43d6ae1f70fda/docs/EVALUATION.md)使用 800 根 15 分钟线预测 64 根，或 400 根小时线预测 20 根。用预测时点之前可用的全部历史预热成交量 EMA，显式传入包含周末的日历。只读取目标处的路径前缀。128、256、512 对照严格截取相同长度的历史，部分长度超出 KiT 训练窗口范围，须单独解读。
4. 以目标收盘价严格高于当前收盘价为上涨。上涨路径比例为原始概率，大于一半预测涨，平票时按路径均价判定。置信度达到 0.70 计高置信度。按币安现货方向计分，比较上一段等长涨跌的趋势延续和公平随机猜测的理论命中率 50%。
5. `outputs/binance/spot/` 中每次运行包含 `run.json`、逐场 `cases/`、`forecasts.csv`、`summary.csv` 和按上涨概率分十箱的 `calibration.csv`。汇总包含方向命中率、高置信度样本数与命中率、覆盖率、Brier 分数、价格绝对误差和绝对对数收益幅度误差。幅度指标衡量终点涨跌大小，不能当作完整路径的实现波动率。
