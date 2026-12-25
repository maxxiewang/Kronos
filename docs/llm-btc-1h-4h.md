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

在 nas/.env 中分别配置各网关。只有模型列表和密钥均已填写的网关才启用。最多共 5 个模型，模型 ID 不得重复。程序自动追加 /chat/completions。不要将密钥提交到 Git。启动后会产生模型费用。保持一个 Worker 实例。

| 网关 | 地址 | 密钥 | 模型 |
|---|---|---|---|
| 腾讯 TokenHub | LLM_BASE_URL | LLM_API_KEY | LLM_MODELS |
| 阿里云百炼 | DASHSCOPE_BASE_URL | DASHSCOPE_API_KEY | DASHSCOPE_MODELS |
| CCAPI | CCAPI_BASE_URL | CCAPI_API_KEY | CCAPI_MODELS |

CCAPI 按 [ccapi.us API 文档](https://ccapi.us/docs/api/) 使用独立 Bearer 密钥和 Chat Completions 接口。确认账户属于 ccapi.us 后，在 nas/.env 的 CCAPI_API_KEY 填入该站专用令牌即可启用 gpt-6.2-sol。密钥分组决定可用模型和价格，见[实时目录](https://ccapi.us/api/geo/catalog/gpt)。留空则跳过。启用后该第三方网关会收到与其他模型相同的提示词和行情。

百炼默认使用北京地域在线推理地址。默认启用腾讯云的 deepseek/deepseek-flash 和 glm-5.3-flash。DASHSCOPE_MODELS 留空时，百炼即使存在密钥也不会发起请求。也可以使用百炼控制台显示的业务空间专属地址，保留 /compatible-mode/v1。参见[百炼 OpenAI 兼容接口](https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope/)。各网关共享同一场次的 V4.1 消息、模型默认思考设置和截止时间。百炼请求采用流式传输，仅拼接最终回答并保存用量，缺少完成标志的响应不计入命中率。仅修改 .env 后也需重新创建独立 LLM Worker 才能加载新配置。

```sh
docker compose -f nas/llm.compose.yaml --profile predict up -d --build worker
docker compose -f nas/llm.compose.yaml logs -f worker
docker compose -f nas/llm.compose.yaml stop worker
```

## btc-v4.1 方向倾向与出手决策

沿用 V3 行情、默认思考模式和网关配置。一次调用返回 bias、decision、confidence 和 reason。bias 为被要求二选一时的 UP 或 DOWN 倾向，decision 只能等于 bias 或 SKIP。优势较小但有可靠依据且符合目标周期时可以出手，不要求所有指标一致。缺少方向依据、多空基本平衡或主要靠猜测时放弃。提示要求依据不超过 300 字。超长文本保留完整依据，在网页折叠显示，不影响有效决策。依据缺失、非字符串或空白仍判异常。旧版因超长被拒的记录仅补充原因，不追溯改变统计或补录盘口。confidence 描述方向倾向，可以为空，不设出手阈值或放弃配额。缺失方向、方向冲突均为格式异常。放弃不请求盘口。

Worker 启动时为旧 predictions 表新增可空的 bias 列。旧记录不回填，按模型、周期、版本分开统计。只读 Web 也能读取迁移前的库。

- 出手率为有效 UP 和 DOWN 次数之和除以所有有效回答数，含尚未结算的回答。最长连续放弃按已记录的场次顺序统计，遇非放弃或非正常状态重新计数。
- 出手命中率只比较已结算的 UP 或 DOWN 决策与官方结果。全部倾向命中率比较所有有效已结算 bias 与官方结果，放弃时倾向命中率只取其中 SKIP 场次。失败、超时、缺失倾向不当作放弃或预测错误。
- 同时观察出手率、样本量和两组命中率。放弃场次的倾向来自同一次调用，可作描述性对照，不能代替独立的强制出手实验。波动率分组使用开盘前目标周期 ATR14 / 收盘价的 30 天分位，低于 25 为低，达到 75 为高，中间为中。仅用于看板分层，不输入额外标签或触发交易。

## V3 起沿用的行情口径

自 btc-v3 起，原 latest 单点字段改为 indicators。5m、15m、1h、4h 各自按 T-3、T-2、T-1、T 提供最近四根已收盘 K 线的指标。T 是本场开盘前最后一根。先用完整预热窗口计算，再截取末四项。相对成交量逐根除以前 20 根均量，不包含本根。

MACD 采用 EMA12 减 EMA26，信号线为 MACD 的 EMA9，柱值为两者之差，不乘 2。EMA20 对 EMA50、MACD 对信号线各有一个最新交叉字段。按展示精度，前差值小于等于零、最新差值大于零记 up，反之记 down，其余为 none。consecutive_higher_lows 只统计输入窗口末尾连续严格抬高的低点次数，遇相等或下降即停止。旧版记录保留原版本，按版本独立统计。

- 每个 UTC 整点起的 240 秒内查询 Polymarket 实际 BTC 1H 和 4H 场次。4H 按市场开盘对齐。不开历史补预测。两个周期同时发现时共用一个行情快照，模型并发请求，最多同时 10 个请求。保持模型默认思考模式，每个模型须在开盘后 240 秒内发出请求，独立等待时间从请求发出起算。nas/.env 中 LLM_MODEL_TIMEOUT_SECONDS 默认 600 秒，连接超时最多 30 秒。达到等待上限或场次结束时仍未收到的结果标为超时，不计入成绩。实时 Worker 在后台并发请求，每轮单独写入已完成结果，继续更新心跳、探测其他场次和查询结算。读取超时限制网络空闲时间，迟到的响应即使返回也不入分。
- 输入为 Binance BTCUSDT 永续已收盘的 5m、15m、1h、4h 各 12、16、24、18 根 OHLCV，按时间正序。4h 从本次开盘向前聚合。技术指标含 EMA20/50、RSI14、MACD 12/26/9、ATR14、相对前 20 根均量。
- 16 个附加数值含 15m、1h、4h 主动买入占比及 OI 变化率，最近已结算资金费率和 7 天分位，4h、24h 区间位置，24h VWAP 偏离，1h、4h 的 ATR/收盘价过去 30 天分位及 ER12，1h 成交量过去 30 天分位。OI 最多滞后 5 分钟。分位使用百分制，ER 在 0 到 1 之间。
- 模型仅看到任务时间、市场标识、结算来源和行情，不提供盘口、历史战绩或工具。模型输入不含实时 Chainlink TWAP 与开盘参考价，不用 Binance 冒充结算价。官方结算按 Gamma 已关闭合约及确定的胜方读取。
- 保存位置为 outputs/llm/btc_1h_4h.sqlite3。markets 保存场次、版本、完整请求消息和官方胜方，predictions 保存模型、响应、耗时、返回后查询到的方向盘口和状态。修改特征或提示词时同步更新 nas/llm_input.py 的 VERSION。
- 每场请求前持久化占位。进程重启会将未完成项标为 interrupted，不重发。超时、无效响应和接口错误单列。命中率分母仅含已结算的有效方向决策。卖一为参考报价，未接入真实下单。

## 离线验证

```sh
.venv/bin/python -m unittest discover -s tests -p test_llm_service.py -v
TMPDIR="$PWD/outputs/llm" .venv/bin/python -m nas.smoke
```

测试使用本地合成行情和模拟接口。上线前需核验 NAS 访问 Binance、Gamma、CLOB 和所选网关的连通性、模型响应结构及延迟。

## 历史输入回放

在仓库根目录运行 `.venv/bin/python -m scripts.replay_llm_inputs`。回放覆盖 2026-08-15 至 08-21 UTC 的开盘场次，BTC 1H 共 168 场、4H 共 42 场。读取 data/backtest/polymarket 下的市场及官方标签，缺失的 Binance USD-M 月度 K 线、资金费率和每日 metrics 从 data.binance.vision 下载到 data/raw/binance/um。1H 历史市场表未包含结算来源，保留 null。4H 使用归档中的来源。

回放使用与 Worker 相同的行情处理、输入校验、请求、响应解析、入库和结算函数。模拟网关固定返回 bias=DOWN、decision=SKIP，使用独立临时数据库，不连接付费网关。按数据时间戳截断，不模拟交易所发布延迟。核验的是输入管线和标签匹配，不评估预测胜率、成交或收益。

产物位于 `outputs/llm/binance_polymarket_BTC_1h_4h_20260815_20260821_btc-v4.1/`。audit.csv 为逐场核对表，summary.json 为统计，两个 request.json 为第一组同期开盘场次发送的请求示例。bytes_utf8 是消息 JSON 的字节数。

## Web 同场对比与结算复盘

首页 `/` 和 `/llm` 都显示 LLM 预测，Kronos 在 `/status`。同场对比排在统计区上方，列表首尾都可翻页，点击每行周期右侧的图标可打开 Predict.fun 的 BTC 场次。1H 按开盘时刻匹配，4H 按包含该开盘时刻的 UTC 四小时窗口匹配。两平台开盘时间错开时，图标悬停提示会注明时差。链接不改变列表中标明的预测与结算来源。

页面停留在顶部时每 30 秒后台更新一次。向下滚动、展开详情或操作表单时暂停更新。同一场恰好有三个模型且全部有效出手、方向相同时，场次旁显示「▲ 一致」或「▼ 一致」。标记仅表示预测方向一致，命中与否以官方结算为准。

顶部可组合筛选模型、市场周期、开盘时间和输入版本。例如先选 DeepSeek 的具体模型，再选 Polymarket · BTC 1H，即可查看该模型的逐场判断、出手命中率和模拟持仓。出手命中率为命中场数除以已结算的出手场数。场次状态只影响列表。单模型模式下，放弃和异常仅看所选模型，三模型一致、涨跌分歧和共同出手仍按同场全部模型判断。涨跌分歧指同场有效决策同时有 UP 和 DOWN。共同出手按当前筛选范围内同周期、同版本出现过的全部模型计算，至少两家，且都给出有效方向并已结算。更换模型阵容后可缩小日期范围。放弃只核对倾向，失败和超时独立展示。

当前 [BTC 1H](https://polymarket.com/event/btc-updown-1h-1798088400) 与 [BTC 4H](https://polymarket.com/event/btc-updown-4h-1798088400) 比较起止时刻 Chainlink BTC/USD 的 60 秒 TWAP，终值不低于起点判涨。以每场原文为准。发现时保存可用规则与参考价，结算时按事件、市场和 condition ID 核对后补充 Gamma 的 priceToBeat 与 finalPrice。元数据缺失不影响官方兑付判定，旧场次不回填。结算记录时间取 closedTime，缺失时取确认时间。以上复盘信息不进入 V4.1 模型请求。

### Polymarket 模拟持仓

每个模型的有效 UP / DOWN 决策返回后，Worker 对相应的方向代币请求一次 [CLOB 卖盘](https://docs.polymarket.com/api-reference/market-data/get-order-book)。单独模拟每个模型，互不消耗其他模型的深度。以实际收到的快照为准，不还原模型返回瞬间的历史盘口。无需钱包或签名，不下单。SKIP、超时和异常不建仓。

- 默认每次买入本金 10 美元，不含费，最高价 100¢。可在 Worker 环境文件设置 `LLM_PM_BUDGET_USD`（至少 1 美元，精确到分）及 `LLM_PM_CAP_CENTS`（大于 0，至多 100）。重建 Worker 后只影响新信号。
- 逐档消耗限价内卖单，数量向下取整到 0.01 份，余款取消。保守要求累计可买份数达到盘口最小单量。校验市场与代币、开盘及结束时间、快照时效。取价耗时或快照年龄超过 10 秒、买卖价交叉、无可用深度等均不建仓，方向记录照常保留。模型独立试算，不考虑传输期间盘口变化和其他交易者抢单。
- 入场快照与成交明细保存在 predictions.quote 的 paper 字段，官方 winner 决定持仓是否已结算。命中每份兑付 1，未中兑付 0。按 [官方手续费公式](https://docs.polymarket.com/trading/fees) 和市场 feeSchedule 逐档估算费用，费率未知仅列毛盈亏。净收益率分母为纳入净盈亏的已结算本金与费用。旧记录不回填。页面手动试算独立，按快照展示毛盈亏。
- 模型表现表和单场记录对所有市场保留原 50¢ 每场 1 份的固定价基准。盘口持仓仅作额外模拟，与基准独立统计。配置错误不会阻止方向预测与手动试算。

## 复用现有 NAS 的 Mihomo

若沿用原 NAS 布局，将本次的 nas/ 放在现有 Kronos/ 下，与 state/、pretrained/ 和原 compose.yaml 同级。单独安全复制已填写的 nas/.env，限制读取权限。只需传输 LLM 部署包内的源码和配置，不必同步本地 outputs/。在 Kronos/ 下运行以下命令。

```sh
test -f state/kronos.sqlite3 && test -s nas/.env &&
chmod 600 nas/.env && mkdir -p outputs/llm &&
docker network inspect hermes-network >/dev/null &&
docker compose -p kronos-llm -f nas/llm.compose.yaml -f nas/llm.mihomo.yaml --profile predict config --quiet &&
docker compose -p kronos-llm -f nas/llm.compose.yaml -f nas/llm.mihomo.yaml --profile predict up -d --build
```

补充配置将原 state/ 只读挂载到新 Web，只有 Worker 的公开行情、盘口和结算请求使用 Mihomo。模型网关保持原网络设置。首次构建需要 Docker 能拉取 Python 镜像及安装依赖。检查新服务可运行 `docker compose -p kronos-llm -f nas/llm.compose.yaml -f nas/llm.mihomo.yaml --profile predict ps`。避免打印未脱敏的 Compose 配置。若使用其他状态目录，先将 KRONOS_STATE_DIR 设为实际绝对路径，同时调整上方文件检查路径。

## Predict.fun BTC 4H

LLM Worker 默认增加 Predict.fun BTC 4H。沿用现有模型配置和 V4.1 特征，三模型每天最多新增 18 次预测请求。可在 Worker 环境文件中设置 `PREDICT_FUN_4H=0` 停止新增场次，已记录的场次仍会查询结算。无需修改 Kronos 或重建数据库。

- Predict.fun 在 UTC 00、04、08、12、16、20 时检查对应的 [公开市场页](https://predict.fun/market/btc-updown-4h-1798056000)。必须匹配页面的起止时间、市场 ID、Up/Down 结果和 Atlas BTC/USDT 1090 规则。站点数据结构变化、页面缺失或规则不符时跳过该场，不借用其他平台的报价或胜方。
- 两家都用 Binance USD-M BTCUSDT 作分析输入。以各自实际开盘点 T 为截止，最后一根 4H 覆盖 [T−4h,T)，其他指标同步重新计算。只有同一开盘点可共享行情。Polymarket 继续使用实际场次，不能硬编码一小时偏移。即使两家同期开盘且 slug 相同，也为两家分别发送任务，记录独立模型回答、盘口与结算。Predict.fun 在库中使用 predict.fun: 前缀和 PREDICT-BTC-4H 分组。
- 结算取 Predict.fun 已确认的胜方，记录时间为本服务确认时间。参考价格来自市场页。应用只解析公开页内的结构化数据，页面布局变动可能需适配。[盘口接口](https://dev.predict.fun/api/markets/get-market-orderbook) 需要单独的 `PREDICT_FUN_API_KEY`，仅供 Worker 使用。缺少时仅保留方向与固定价模拟。Down 卖盘按 Up 买盘的互补价格计算，未返回最小单量时无法核验该限制。
