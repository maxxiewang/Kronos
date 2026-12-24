# BTC 1H / 4H 实时方向预测

从仓库根目录操作。新增的 `nas/llm.compose.yaml` 使用独立的 Compose 项目名 `kronos-llm`。原 Kronos 的镜像、容器、端口、策略和数据库都不需要更新。新 Web 容器从原状态目录只读展示 Kronos，同时在顶部提供 LLM 预测入口。原先运行的 3083 页面保持原样。

## 先预览看板

在安装 Python 3.11、Flask、pandas、numpy、requests 的环境中可本地运行以下命令。打开 http://127.0.0.1:3084/llm ，未启动 Worker 时页面为空。

```sh
.venv/bin/python -m flask --app nas.dashboard run --port 3084
```

NAS 需要仓库源码及 Docker Compose v2。将 KRONOS_STATE_DIR 指向已有 kronos.sqlite3 所在目录，整个目录按只读方式挂载。网关配置仅供 Worker 使用。首次准备配置时保留已有文件。

```sh
export KRONOS_STATE_DIR=/absolute/path/to/Kronos/state
mkdir -p outputs/llm
test -f nas/.env || (umask 077 && cp nas/.env.example nas/.env)
docker compose -f nas/llm.compose.yaml up -d --build web
```

新看板地址为 http://NAS_IP:3084/status 和 http://NAS_IP:3084/llm 。默认不启动预测，不请求模型。看板未提供登录验证，仅限受信任内网。若本机原服务需要代理，新 Worker 也要能独立访问对应网络，按实际情况在 nas/.env 设置 HTTP_PROXY、HTTPS_PROXY 和 NO_PROXY。新项目不会自动加入原 NAS 代理网络。

## 启用实时预测

在 nas/.env 中分别设置两个网关。只有模型列表和密钥均已填写的网关才启用。最多共 5 个模型，模型 ID 不得重复。程序自动追加 /chat/completions。不要将密钥提交到 Git。启动后会产生模型费用。保持一个 Worker 实例。

| 网关 | 地址 | 密钥 | 模型 |
|---|---|---|---|
| 腾讯 TokenHub | LLM_BASE_URL | LLM_API_KEY | LLM_MODELS |
| 阿里云百炼 | DASHSCOPE_BASE_URL | DASHSCOPE_API_KEY | DASHSCOPE_MODELS |

百炼默认使用北京地域在线推理地址。填入同地域的普通百炼 API Key 即可启用 qwen4-max 和 qwen3.8-flash。也可以使用百炼控制台显示的业务空间专属地址，保留 /compatible-mode/v1。参见[百炼 OpenAI 兼容接口](https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope/)。两家共享同一场次的 V3 消息、模型默认思考设置和截止时间。百炼请求采用流式传输，仅拼接最终回答并保存用量，缺少完成标志的响应不计入命中率。仅修改 .env 后也需重新创建独立 LLM Worker 才能加载新配置。

```sh
docker compose -f nas/llm.compose.yaml --profile predict up -d --build worker
docker compose -f nas/llm.compose.yaml logs -f worker
docker compose -f nas/llm.compose.yaml stop worker
```

## btc-v3 口径

自 btc-v3 起，原 latest 单点字段改为 indicators。5m、15m、1h、4h 各自按 T-3、T-2、T-1、T 提供最近四根已收盘 K 线的指标。T 是本场开盘前最后一根。先用完整预热窗口计算，再截取末四项。相对成交量逐根除以前 20 根均量，不包含本根。

MACD 采用 EMA12 减 EMA26，信号线为 MACD 的 EMA9，柱值为两者之差，不乘 2。EMA20 对 EMA50、MACD 对信号线各有一个最新交叉字段。按展示精度，前差值小于等于零、最新差值大于零记 up，反之记 down，其余为 none。consecutive_higher_lows 只统计输入窗口末尾连续严格抬高的低点次数，遇相等或下降即停止。旧版记录保留原版本，按版本独立统计。

- 每个 UTC 整点起的 120 秒内查询 Polymarket 实际 BTC 1H 和 4H 场次。4H 按市场开盘对齐。不开历史补预测。两个周期同时发现时共用一个行情快照，模型并发请求，最多同时 10 个请求。保持模型默认思考模式，读取超时按距开盘后 120 秒的剩余时间设置，逾期响应不计入成绩。
- 输入为 Binance BTCUSDT 永续已收盘的 5m、15m、1h、4h 各 12、16、24、18 根 OHLCV，按时间正序。4h 从本次开盘向前聚合。技术指标含 EMA20/50、RSI14、MACD 12/26/9、ATR14、相对前 20 根均量。
- 16 个附加数值含 15m、1h、4h 主动买入占比及 OI 变化率，最近已结算资金费率和 7 天分位，4h、24h 区间位置，24h VWAP 偏离，1h、4h 的 ATR/收盘价过去 30 天分位及 ER12，1h 成交量过去 30 天分位。OI 最多滞后 5 分钟。分位使用百分制，ER 在 0 到 1 之间。
- 模型仅看到任务时间、市场标识、结算来源和行情，不提供盘口、历史战绩或工具。尚未接入实时 Chainlink TWAP 与开盘参考价，不用 Binance 冒充结算价。官方结算按 Gamma 已关闭合约及确定的胜方读取。
- 保存位置为 outputs/llm/btc_1h_4h.sqlite3。markets 保存场次、版本、完整请求消息和官方胜方，predictions 保存模型、响应、耗时、返回后查询到的方向盘口和状态。修改特征或提示词时同步更新 nas/llm_input.py 的 VERSION。
- 每场请求前持久化占位。进程重启会将未完成项标为 interrupted，不重发。超时、无效响应和接口错误单列。命中率分母仅含已结算的有效方向决策。卖一为参考报价，未模拟成交或计算净收益，未接入真实下单。

## 离线验证

```sh
.venv/bin/python -m unittest discover -s tests -p test_llm_service.py -v
TMPDIR="$PWD/outputs/llm" .venv/bin/python -m nas.smoke
```

测试使用本地合成行情和模拟接口。上线前需核验 NAS 访问 Binance、Gamma、CLOB 和所选网关的连通性、模型响应结构及延迟。

## 历史输入回放

在仓库根目录运行 `.venv/bin/python -m scripts.replay_llm_inputs`。回放覆盖 2026-08-15 至 08-21 UTC 的开盘场次，BTC 1H 共 168 场、4H 共 42 场。读取 data/backtest/polymarket 下的市场及官方标签，缺失的 Binance USD-M 月度 K 线、资金费率和每日 metrics 从 data.binance.vision 下载到 data/raw/binance/um。1H 历史市场表未包含结算来源，保留 null。4H 使用归档中的来源。

回放使用与 Worker 相同的行情处理、输入校验、请求、响应解析、入库和结算函数。模拟网关固定返回 SKIP，使用独立临时数据库，不连接付费网关。按数据时间戳截断，不模拟交易所发布延迟。核验的是输入管线和标签匹配，不评估预测胜率、成交或收益。

产物位于 `outputs/llm/binance_polymarket_BTC_1h_4h_20260815_20260821_btc-v3/`。audit.csv 为逐场核对表，summary.json 为统计，两个 request.json 为第一组同期开盘场次发送的请求示例。bytes_utf8 是消息 JSON 的字节数。
