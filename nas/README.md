# Kronos NAS 部署

适用绿联 DXP4800 Pro（Intel x86-64，16 GB 内存）。一个 Compose 项目包含后台 Worker 和 Web 状态页面，镜像采用 Linux amd64 CPU 版 PyTorch。默认启用 BTC、HYPE 两个币种，共享三套常驻模型权重。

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

镜像由 [GitHub Actions](https://github.com/maxxiewang/Kronos/actions) 构建发布。按现有 NAS 的方式先拉取 GHCR 镜像，再启动 Compose。Docker 引擎的镜像拉取网络配置独立于运行容器内的代理变量。若 GHCR 要求登录，使用 NAS 上已有的 GHCR 认证。

```sh
docker pull ghcr.io/maxxiewang/kronos:latest
docker compose up -d
docker compose ps
docker compose logs -f kronos-worker
```

浏览器访问 `http://NAS_IP:3083/status`。在 UGOS 图形界面里也可先拉镜像，再导入此 Compose 项目。

默认使用 CPU 4 线程。可以在 Compose 的环境变量中调整 `KRONOS_ASSETS` 和 `OMP_NUM_THREADS`。需要换端口时修改 `KRONOS_PORT`。更新镜像后重新执行 pull 和 up。需要停服务时执行 `docker compose down`。保留 `state/` 可保留历史、门槛和模拟结果。

GitHub Actions 按 `nas/Dockerfile.runtime` 和 `nas/requirements.txt` 的内容为 Python/PyTorch 依赖镜像生成固定版本标签。业务代码镜像在该版本上追加应用层，NAS 更新时复用已下载的依赖层。初始依赖版本直接沿用已发布的镜像层。只有依赖版本或 Python 基础镜像变化时才构建新的依赖镜像。

## 运行规则

- 实时数据来自 Binance 永续公开 K 线、Polymarket Gamma 场次、CLOB 公开盘口和 Data API v2 成交。
- Binance 主接口为 `fapi.binance.com`，发生连接或数据错误时使用提供同一 USD-M K 线的 `www.binance.com/fapi/v1/klines`。Mihomo 需能访问两个域名。开盘失败时保留具体错误与重试次数。
- 开盘根据实际市场起止时间对齐最近 240 根已收盘 4h K 线。Mini、Small、Base 各保存 30 条原始预测路径，采用各币种 WFO 门槛进行三模型同向、票数和 Q20 筛选。
- 每次决策的原始路径、模型票数和原因都保存到 SQLite。固定 50¢ 每场模拟买入 1 份，记录当时可用的盘口 bid/ask。默认开盘等待上限五分钟。
- 已入场场次一小时后，用最近 240 根 1h K 线和 Mini、Small 各 30 条剩余三小时预测计算重估特征。第 61–65 分钟的第一个已完成且有成交的分钟收盘价作为参考。若可用滚动样本不少于 48，估计价值比参考价格低至少 2¢ 时模拟退出。样本不足、无成交或错过窗口时保持持仓至官方结算。
- 入口门槛每 30 天，用此前 60 天币安原生 4h K 线重新选择。初始折和带价格的历史退出校准样本来自本工程已验证回测。初始折有效期过后，Worker 在线重新校准。原始预测模型权重保持固定。
- 2026-12-21 的初始退出校准有效样本 BTC 147、HYPE 2。只有满足 48 笔门槛时启用校准退出。之后用已结算的本地模拟记录和仍在窗口内的历史记录滚动更新。
- Web 状态页展示后台心跳、当前市场、每个模型投票、门槛、开盘信号、一小时重估、最新失败原因、官方结果和累计模拟盈亏。全部交易为固定价模拟，接口使用公开读取。
- 空白启动先读取当前市场。如果已经过了开盘等待窗口，则记录跳过，下一场正常开始。重启通过场次 slug 幂等地恢复已有模拟持仓。

## 本地与构建验证

`python -m nas.smoke` 验证模拟入场、重估、提前退出、结算、重启恢复、DB 与 Web 接口。模型和行情的实际连接从本机进行了真实推理验证。GitHub Actions 在构建成功后验证 Compose 和容器，再推送 latest 与提交 SHA 标签。

生成初始 WFO 与退出历史数据的脚本为 `scripts/prepare_nas_seed.py`。数据、权重和运行数据库不需要提交进 Git。
