# Polymarket BTC 4 小时用 Chainlink 重预测后退出

原 Binance 版本的全历史最高毛收益规则为统计重估加 Mini、Small 新预测，1,018 笔固定 50¢ 模拟买入后，325 笔提前卖出，毛赚 $49.58。相同入场持有到结算毛赚 $38.00。

本次沿用此前配对对照中的 373 个 Polymarket 4 小时窗口，开盘预测复用 Mini、Small、Base 用前 240 根已收盘 Chainlink 4 小时 OHLC 生成的路径。每场模拟买 1 份，成本 50¢。评分用 Polymarket 官方结果。Chainlink 行情来自 Polymarket 网站的 BTC/USD 60 秒 TWAP，OHLC 两次推理都用工程内已验证的时间边界。

## 重新预测和卖出

- 第一小时收盘后，Mini、Small 各用前 240 根已收盘 Chainlink 1 小时 OHLC，生成 30 条覆盖剩余三小时的路径。
- 各路径的最后收盘预测与原 4 小时场次开盘基准比较，高于或等于开盘基准为涨。以 Polymarket 的官方 Price to Beat 为优先基准，字段缺失时使用同数据流 K 线的开盘价。实际结算价格只用于核对来源。
- 用前一小时实际 Chainlink 同向变动、开盘票数和 Q20 校正结算概率，并比较再加 Mini、Small 同向路径占比的版本。概率沿用原正则逻辑回归、价格偏置和滚动校准方式。
- 卖价取与原回测相同的成交口径。开盘后第 61–65 个分钟内，第一个有成交的分钟收盘价作为模拟卖价。估计结算价值低于卖价至少 2¢ 时卖出。无符合条件的价格或估值则持有至结算。同步模拟提前卖出多计 1¢、2¢ 的成本情景。

## 两个校准范围

- `original_entry_gates` 用老基线每折事前选好的票数与 Q20 门槛，对 Chainlink 的开盘预测筛选。退出估值每 30 天重算，最多用过去 60 天已结算、且有检查点价格的入场，至少 48 笔。对比同批入场持有到结算、只做统计重估、统计重估加 Mini、Small 新预测。
- `chainlink_entry_refit` 用 Chainlink 先完成 240 根预热，再用 360 根已结束的 4 小时预测及 Chainlink 开收涨跌重选门槛。原候选票数、Q20、20% 保留率下限、Wilson 下界均沿用。第一个有完整训练窗口的切点为 2026-12-16 00:00 UTC，后面只有 14 场。首次退出估值在切点上用新门槛回筛此前 60 天已经结算的窗口来初始化。训练与测试按可用时间分开。

summary.csv 汇总毛盈亏和费用情景。decisions.csv 保存逐场开仓、盘口记录、概率及两种门槛方案的卖出标记。exit_folds.csv 列出训练与测试样本。native_entry_calibration.csv 保留 360 个 Chainlink 校准窗口。paths.npz 保存新增的原生 4 小时预测路径和检查点 3 小时路径。audit.json 包含结算基准覆盖和原 Binance 同期对照。

[Polymarket 60 秒 TWAP 规则](https://docs.polymarket.com/changelog/predictions) · [Polymarket 历史事件数据](https://docs.polymarket.com/api-reference/events/list-events-keyset-pagination)
