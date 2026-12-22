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

### 推荐：保留本地运行镜像，单独更新程序

每次构建会单独生成约 100 KB 的 `kronos-local-app-*.zip`，在 GitHub Actions 对应构建的 `kronos-nas-app` artifact 中下载。已有 Kronos 镜像的 NAS 将程序包解压至项目的 `state/` 目录，使用包内的 `compose-local-app.yaml`。Worker 和 Web 分别把同一个 `state/kronos-app/` 目录只读挂载至 `/app`，并使用本地已有的 `ghcr.io/maxxiewang/kronos:latest` 镜像作为运行环境，`pull_policy: never`。

新安装时可以先下载包内 `compose-fixed-runtime.yaml` 指定的固定版本 CPU 运行环境镜像，再采用该配置。固定运行环境由 Python 基础镜像及依赖清单的内容确定，对应 Docker 镜像标签只随依赖配方变化。

后续更新只需停止两个容器、替换 `state/kronos-app/` 内的程序文件、启动已有容器。不要删除本地运行镜像。无需重新创建项目或拉取完整应用镜像。仅依赖环境升级或本地运行镜像被移除时才需重新下载安装运行环境。若绿联界面单独提供拉取或更新镜像的操作，请选择使用已有本地镜像。

普通代码、页面或策略更新只发布独立程序包，并用固定运行环境完成容器测试。GHCR 的完整 `latest` 镜像标签在这类更新中保持固定，避免 NAS 将应用小改动识别为新镜像。只有构建新的依赖版本或手动运行完整镜像发布工作流时才更新 `latest`。

### 常规完整应用镜像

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

GitHub Actions 按 `nas/Dockerfile.runtime` 和 `nas/requirements.txt` 的内容为 Python/PyTorch 依赖镜像生成固定版本标签。业务代码镜像在该版本上追加应用层，NAS 更新时复用已下载的依赖层。初始依赖版本直接沿用已发布的镜像层。只有依赖版本或 Python 基础镜像变化时才构建新的依赖镜像。

## 运行规则

| 策略 | BTC 1H | BTC 4H |
|---|---|---|
| 历史输入 | 最近 240 根已收盘 1h K 线 | 最近 240 根已收盘 4h K 线 |
| 方向 | Mini、Small、Base 各 30 条路径，三模型同向 | 同左 |
| 票数、Q20 | 60 天校准、30 天应用的原基线门槛 | 同左，使用独立的 4H 门槛 |
| 额外幅度 | 中位同向预测幅度固定达到 0.20% | 中位同向预测幅度达到严格滚动 10% 档的门槛 |
| 模拟持仓 | 固定 50¢ 买入 1 份并持有至官方结算 | 同左 |

- 行情使用 Binance 永续公开 K 线，场次及结算来自 Polymarket Gamma，入场时有需求则记录 CLOB 公开盘口 bid/ask。两个周期使用自己的真实开盘、结束时间。
- 每场的额外幅度为 90 条预测路径相对于场次开盘前已知 Binance 收盘价的同向涨跌幅中位数。Q20 采用过去 24 小时对应周期的典型波动计算。
- BTC 1H 直接使用与其开盘时刻对齐的已收盘小时线。若 BTC 4H 开盘与 Binance 原生 4H 边界错开，使用开盘前已经收盘的 960 根小时线聚合成 240 根与实际开盘对齐的 4H 输入。
- Binance 主接口为 `fapi.binance.com`，发生连接或数据错误时切换至 `www.binance.com/fapi/v1/klines`。1H 滚动校准所需的 1,680 根历史小时线分页获取，并验证完整性和收盘时间。
- 两条策略均每 30 天重新选择票数及 Q20。BTC 4H 同时按前 60 天 5% 至 10% 的校准入场量选额外幅度门槛。BTC 1H 的额外幅度始终为 0.20%。校准用 Binance 原生时间窗及已结束标签。新折推理分批执行，允许两个周期的新场次在校准批次之间处理，校准尚未就绪且超过开盘窗口的场次记为跳过。
- 初始折来自已核对的回测归档，适用 2026-12-09 08:00 UTC 至 2027-01-08 08:00 UTC。BTC 1H 初始票数门槛 0、Q20 门槛 −0.25，固定幅度 0.20%。BTC 4H 初始票数门槛 0、Q20 不限，严格滚动幅度门槛约 0.3893%。
- 每场原始预测路径、方向、票数、Q20、参考价、预测幅度及跳过原因保存到 SQLite。两条策略分别存储场次与门槛，并分别统计出手率、命中率和模拟盈亏。默认开盘等待上限为 5 分钟，错过开盘时记录跳过。
- Web 状态页按 BTC 1H 与 BTC 4H 展示当前市场、门槛、模型结果、独立历史记录及累计指标。持有期间等待 Polymarket 官方双元结算。
- 已有数据库中的历史记录仍保存在原有记录中，新策略记录使用独立的键。后台仅发现和处理这两条配置的策略场次。空白启动读取当前市场，重启根据策略与场次标识幂等恢复。

## 本地与构建验证

`python -m nas.smoke` 验证两个周期的时间对齐、分页 K 线、入场筛选、独立持仓、官方结算、旧数据库兼容、重启恢复及页面接口。GitHub Actions 在构建成功后验证 Compose 和容器，再推送 latest 与提交 SHA 标签。

生成初始门槛的脚本为 `scripts/prepare_nas_seed.py`，依赖 BTC 1H 和 4H 幅度回测的逐场结果。策略详情见 [BTC 1H 回测](../docs/kronos-btc-1h-magnitude-entry.md) 和 [BTC 4H 回测](../docs/kronos-btc-4h-magnitude-entry.md)。
