# Kronos NAS 部署

适用绿联 DXP4800 Pro（Intel x86-64，16 GB 内存）。一个 Compose 项目包含后台 Worker 和 Web 状态页面，镜像采用 Linux amd64 CPU 版 PyTorch。运行 BTC 1H 和 BTC 4H 两条独立策略，共享三套常驻模型权重。

## NAS 文件目录

将本项目的 `nas/compose.yaml` 拷贝到 NAS 上的 Kronos 项目目录，将本机 `downloads/pretrained/` 的内容拷贝到该目录的 `pretrained/` 中。

```text
Kronos/
  compose.yaml
  pretrained/
    Kronos-mini/
      config.json
      model.safetensors
    Kronos-small/
    Kronos-base/
    Kronos-Tokenizer-2k/
    Kronos-Tokenizer-base/
  state/
```

预训练目录内五组文件需完整。状态数据库由 Worker 创建。Worker 通过外部网络 `hermes-network` 调用 `http://mihomo:7890`。模型权重通过只读挂载加载。Web 连接同一状态目录，默认端口 3083。

## 启动和更新

从旧版切换到 Predict.fun 时，请同步更新所有运行中的预测、看板和执行器服务，移除旧代码覆盖挂载。见[绿联升级说明](../docs/llm-btc-1h-4h.md#从旧版升级)。

镜像由 [GitHub Actions](https://github.com/maxxiewang/Kronos/actions) 构建发布。按现有 NAS 的方式先拉取 GHCR 镜像，再启动 Compose。Docker 引擎的镜像拉取网络配置独立于运行容器内的代理变量。若 GHCR 要求登录，使用 NAS 上已有的 GHCR 认证。

```sh
docker pull ghcr.io/maxxiewang/kronos:latest
docker compose up -d
docker compose ps
docker compose logs -f kronos-worker
```

浏览器访问 `http://NAS_IP:3083/status`。在 UGOS 图形界面里也可先拉镜像，再导入此 Compose 项目。

默认使用 CPU 4 线程，可通过 `OMP_NUM_THREADS` 调整。需要换端口时修改 `KRONOS_PORT`。更新现有 NAS 项目时，在原 Compose 目录执行：

```sh
docker pull ghcr.io/maxxiewang/kronos:latest
docker compose up -d --force-recreate kronos-worker kronos-web
docker compose ps
```

Worker 和 Web 都使用新镜像，原 Compose 文件可以继续使用。旧版 `KRONOS_ASSETS` 环境变量无需专门清理，新 Worker 固定运行两条 BTC 策略。保留 `pretrained/` 与 `state/` 目录即可复用权重和 SQLite 历史记录。需要停服务时执行 `docker compose down`。

标准 Compose 部署的应用文件来自镜像本身，`state` 目录仅用于运行状态和 SQLite。曾经采用本地程序挂载的部署在切换回 `nas/compose.yaml`、确认两个容器均已运行新版镜像后，即可移除 `state/kronos-app/`。

GitHub Actions 根据 `nas/Dockerfile.runtime` 和 `nas/requirements.txt` 锁定 Python/PyTorch 依赖镜像。当前依赖版本直接使用不可变的原始镜像摘要，业务代码镜像仅在其上追加应用层。每次更新代码仍发布 `latest` 镜像，发布前校验候选镜像与锁定运行环境的所有层摘要，并记录与上一版 `latest` 不共用的层大小。只有依赖版本或 Python 基础镜像变化时才构建新的依赖镜像。NAS 保留已缓存的同一运行环境层时，更新只需要下载新的应用层。

当前锁定的原始运行环境是 2026-12-21 02:24 UTC 构建的版本（镜像标签 `sha-ee4922330a0f`，torch 安装记录修改时间 `2026-12-21T02:24:59+00:00`），与现有 NAS 已缓存的实际运行环境核对一致。不要在拉取新版镜像前删除该本地镜像或清理镜像层。

## 运行规则

| 策略 | BTC 1H | BTC 4H |
|---|---|---|
| 历史输入 | 最近 240 根已收盘 1h K 线 | 最近 240 根已收盘 4h K 线 |
| 方向 | Mini、Small、Base 各 30 条路径，三模型同向 | 同左 |
| 票数、Q20 | 60 天校准、30 天应用的原基线门槛 | 同左，使用独立的 4H 门槛 |
| 额外幅度 | 中位同向预测幅度固定达到 0.20% | 中位同向预测幅度达到严格滚动 10% 档的门槛 |
| 模拟持仓 | 固定 50¢ 买入 1 份并持有至官方结算 | 同左 |

- 行情使用 Binance 永续公开 K 线，两个周期的场次和结算只来自 Predict.fun。1H 使用 Binance 现货 BTC/USDT 小时线规则，4H 使用 Atlas BTC/USDT 1090 起止价规则，两者持平判涨。胜方以平台正式公布的结果为准。配置 PREDICT_FUN_API_KEY 后可记录盘口，缺少密钥不影响固定价模拟。
- 每场的额外幅度为 90 条预测路径相对于场次开盘前已知 Binance 收盘价的同向涨跌幅中位数。Q20 采用过去 24 小时对应周期的典型波动计算。
- BTC 1H 直接使用与其开盘时刻对齐的已收盘小时线。BTC 4H 按 UTC 00、04、08、12、16、20 时开盘。
- Binance 主接口为 `fapi.binance.com`，发生连接或数据错误时切换至 `www.binance.com/fapi/v1/klines`。1H 滚动校准所需的 1,680 根历史小时线分页获取，并验证完整性和收盘时间。
- 两条策略均每 30 天重新选择票数及 Q20。BTC 4H 同时按前 60 天 5% 至 10% 的校准入场量选额外幅度门槛。BTC 1H 的额外幅度始终为 0.20%。校准用 Binance 原生时间窗及已结束标签。新折推理分批执行，允许两个周期的新场次在校准批次之间处理，校准尚未就绪且超过开盘窗口的场次记为跳过。
- 初始折来自已核对的回测归档，适用 2026-12-09 08:00 UTC 至 2027-01-08 08:00 UTC。BTC 1H 初始票数门槛 0、Q20 门槛 −0.25，固定幅度 0.20%。BTC 4H 初始票数门槛 0、Q20 不限，严格滚动幅度门槛约 0.3893%。
- 每场原始预测路径、方向、票数、Q20、参考价、预测幅度及跳过原因保存到 SQLite。两条策略分别存储场次与门槛，并分别统计出手率、命中率和模拟盈亏。默认开盘等待上限为 5 分钟，错过开盘时记录跳过。
- Web 状态页按 BTC 1H 与 BTC 4H 展示当前市场、门槛、模型结果、独立历史记录及累计指标。持有期间等待 Predict.fun 官方结算。旧平台数据保留在库中，不再参与结算或统计。
- 已有数据库中的历史记录仍保存在原有记录中，新策略记录使用独立的键。后台仅发现和处理这两条配置的策略场次。空白启动读取当前市场，重启根据策略与场次标识幂等恢复。

## 本地与构建验证

`python -m nas.smoke` 验证两个周期的时间对齐、分页 K 线、入场筛选、独立持仓、官方结算、旧数据库兼容、重启恢复及页面接口。GitHub Actions 在构建成功后验证 Compose 和容器，再推送 latest 与提交 SHA 标签。

生成初始门槛的脚本为 `scripts/prepare_nas_seed.py`，依赖 BTC 1H 和 4H 幅度回测的逐场结果。策略详情见 [BTC 1H 回测](../docs/kronos-btc-1h-magnitude-entry.md) 和 [BTC 4H 回测](../docs/kronos-btc-4h-magnitude-entry.md)。
