# Predict.fun BTC 1H 独立执行器

仅使用 DeepSeek Flash、GLM Flash 与 GPT-6.2-sol 在 Predict.fun BTC 1H 同一场的有效 decision。三者同为 UP 或同为 DOWN 才执行。任一 SKIP、缺失、异常、超时、方向分歧均无订单。无需新增模型请求。仅接受 `PREDICT-BTC-1H` 的新信号，核对官方场次、起止时间和市场 ID 后才允许签单。场次按 Binance BTC/USDT 现货 1H 规则，以 Predict.fun 公布的胜方结算。4H 保持模拟。

按起止时间、币种、规则、交易状态及结果代币核对 Predict.fun Legacy 合约。仅买入。每小时至多提交一次，金额固定为 1 USDT。共识形成后立即提交一笔 MARKET 买单，从所选方向最低卖价向上扫至 80¢（含）。UP 使用卖盘，DOWN 使用 1 减去 UP 买盘价。签名固定支付上限 1 USDT，按全额支出对应最低 1.25 份，签名价格上限为每份 80¢（手续费前）。首次有效快照无合格卖盘就放弃整场。未成交部分立即取消。允许部分成交意味着实际收到可能不到 1 份，买入手续费也可能减少实收份额。无自动补单、卖出、赎回或授权。全天最多提交 24 USDT 买单。

例如快照中 51¢ 档深度充足，撮合时只剩 52¢、60¢ 和 81¢ 三档，订单允许吃到前两档，81¢ 超出签名上限。每场提交一次，一笔订单可以吃多档。若盘口在提交后变化，成交量和实际支出取决于平台撮合。

执行器保留快照预计成交均价作为 pricePerShare。按 Legacy SDK 的 isMinAmountOut 买入语义，以快照中为花完预算需要吃到的最后一档（若深度不足则为最后合格档）为基准，取 slippageBps = ceil(10000 × (1 − 该档价格 / 0.80))。例如 51¢ 对应 3625，79¢ 对应 125，80¢ 对应 0。此百分比指最低份额的变化。半个基点时容差向上取整，签名 takerAmount 独立固定为 1.25 × 10^18，避免容差取整推高签名价格。该行为已离线检查，实际撮合由平台决定。

## 准备

将 nas/predict-live.compose.yaml 与 nas/predict.env.example 放到 NAS 上原 compose.yaml 同级。使用包含 nas.predict_live 和 SDK 的新版 GHCR 镜像，从旧信号源升级时需同步更新 LLM Worker、Kronos Worker、Web 和执行器，移除旧版 Python 覆盖挂载。执行器独立项目，只读挂载 outputs/llm，另写 outputs/predict-live。不要同时运行使用不同账本的副本，重启或升级保留账本。

```sh
umask 077
mkdir -p predict-secrets outputs/predict-live
test -f predict.env || cp predict.env.example predict.env
chmod 600 predict.env
chmod 700 predict-secrets
```

若现有部署配置了代理，执行器可通过外部 Docker 网络 `hermes-network` 访问 `http://mihomo:7890`。合并部署时将执行器的代理环境变量和 networks 一并复制，已有的顶层 mihomo 网络定义可复用。代理环境变量也可能影响 RPC。更改 Compose 后只需重建执行器容器，无需更新镜像。预演时可在容器内检查代理选择和公开接口连通性，预期输出为 True 和 200。此检查不验证交易权限。

```sh
python -c 'import requests as r; u="https://api.predict.fun/cdn-cgi/trace"; print(r.utils.get_environ_proxies(u).get("https")=="http://mihomo:7890", r.get(u,timeout=10).status_code)'
```

在 NAS 上填写 predict.env。先用 PREDICT_LIVE=0 和 [开发者 API Key](https://developers.predict.fun) 预演。预演只读市场，使用单独的 preview.sqlite3。实盘需在 PREDICT_ACCOUNT 填 [Predict Account 地址](https://predict.fun/portfolio)，将该账户对应的 Privy 钱包私钥单独保存在 predict-secrets/privy_key 纯文本文件内，权限设为 600。不要发送私钥、提交 Git、写进 llm.env 或交给 Web 和模型容器。优先使用独立小额账户。核对 [官方登录说明](https://dev.predict.fun/trading/authentication)、账户 USDT 余额与 [Legacy 授权](https://dev.predict.fun/legacy/trading/approvals)。可选填 PREDICT_RPC_URL 指向 BNB 主网 RPC。

```sh
docker pull ghcr.io/maxxiewang/kronos:latest
docker compose -f predict-live.compose.yaml up -d
docker compose -f predict-live.compose.yaml logs -f predict-executor
```

检查预演后，仅当需要实盘时设置 PREDICT_LIVE=1，并重新创建执行器。只处理启动后才形成的共识，不追买历史场次。停止命令不会撤销已发出的订单。

```sh
docker compose -f predict-live.compose.yaml up -d --force-recreate predict-executor
docker compose -f predict-live.compose.yaml stop predict-executor
```

实盘在 outputs/predict-live/attempts.sqlite3 先登记再提交。ACCEPTED 表示接口接受，成交以订单查询的 filled_wei 与平台记录为准。SUBMISSION_UNKNOWN 表示结果未确认，按 hash 查单，不重发。每 30 秒查一次过去 24 小时内未确认订单，持续失败时在平台人工核对。任何情况下都不要删除账本重试。原 Web 只显示模型与模拟结果，不显示实际交易。

## 订单故障排查

提交前先把 SUBMISSION_UNKNOWN 写入账本以防重复，新版此时的日志显示 SUBMITTING。提交失败时先看 POST /orders 的 HTTP 状态与 error 字段。GET /orders/{hash} 的 404 只说明查单时未找到该订单。旧版可能把明确被拒的订单记为 CHECK_MANUALLY，升级不会改写历史记录。请在平台核对，保留账本，不要补单。

### POST /orders 返回 403 forbidden

按 [Predict.fun 旧版协议错误说明](https://dev.predict.fun/zh/legacy/resources/errors)，平台可能限制交易地区或钱包。行情可读、登录成功都不能证明有交易权限。新版收到 HTTP 403 且 error 为 forbidden 时记为 `REJECTED:forbidden`，保留该场记录并停止查这笔单。只有 HTTP 403 而没有平台错误码时，仍按未确认处理。

- `hint=restricted_region` 表示平台的说明明确提到司法辖区限制。核对[平台服务条款](https://docs.predict.fun/terms-of-service)，不要通过代理规避限制。
- `hint=check_region_or_wallet` 表示无法细分原因。可向平台支持提供订单哈希、UTC 时间和日志中可用的 `trace`，请其核查交易资格。不要提供密钥、签名或 JWT。

以下只读检查可在旧版运行中的独立容器上使用，无需开启实盘或发单。合并部署时去掉 `-f predict-live.compose.yaml`。只输出当前请求的边缘节点识别到的出口地区代码，无法还原历史请求，也无法判断钱包权限。

```sh
docker compose -f predict-live.compose.yaml exec -T predict-executor python -c 'import requests, re
r = requests.get("https://api.predict.fun/cdn-cgi/trace", timeout=10, allow_redirects=False)
m = re.search(r"^loc=([A-Z]{2})$", r.text, re.M)
print("HTTP", r.status_code, "loc", m[1] if m else "unknown")'
```

### 已受理但 CANCELLED filled_wei=0

这笔订单已取消，已结算份额为零。执行器提交的是 MARKET 市价单，允许部分成交，未成交部分立即取消，不会留在订单簿上。若撮合时 80¢ 以内的合格深度已耗尽，仍可能零成交。平台还可能在受理后检查余额和授权，或在结算失败时取消订单。参见 [Legacy 下单说明](https://dev.predict.fun/legacy/trading/place-orders)和[订单生命周期](https://dev.predict.fun/legacy/trading/order-lifecycle)。

旧版固定零滑点，签名价格会受快照档位限制。升级请使用新版镜像，保留原有挂载和账本。预演日志出现 `MARKET sweep` 和 `cap_cents=80` 表示容器已载入新版扫单逻辑。不要重发旧订单。

按同一个订单哈希查看执行器日志。提交时记录均价、最低接收份额（均为 wei）、滑点和快照年龄。实盘产生信号时会短暂订阅[钱包事件](https://dev.predict.fun/websocket/how-tos/follow-your-orders)，与查市场并行启动，提交不等待订阅。连接后监听约 90 秒，若订阅尚未就绪，可能错过早期事件。只记录本单事件名和已知原因，不记录 JWT、签名或原始事件。订阅失败或断线可能丢失原因，不改变 REST 查单和防重逻辑。平台不会回放历史事件。

- `orderNotAccepted` 和 `reason=noMarketMatch` 表示在允许条件下没有撮合成功。
- `orderTransactionFailed` 表示已尝试链上结算但失败，需要核对该账户余额、授权和交易记录。
- `reason=unspecified` 表示该事件没有可识别的原因。若没有其他事件可解释，需向平台支持提供订单哈希和时间查询。

### 按哈希核对订单

仅在含有 --check-order 的新版镜像中，使用以下命令单次认证并查询后退出。旧镜像会忽略参数并启动交易循环，务必保留前置检查。将 ORDER_HASH 设置为完整 0x 开头的订单哈希。

```sh
docker compose exec -T predict-executor sh -c 'grep -q -- "--check-order" /app/nas/predict_live.py && python -m nas.predict_live --check-order "$1"' sh "$ORDER_HASH"
```

合并部署在现有 compose.yaml 时直接运行。独立部署时在 docker compose 后加 -f predict-live.compose.yaml。

未确认提交且连续三次查单返回 HTTP 404 和 not_found 时，标为 CHECK_MANUALLY 并暂停自动查询。这表示需要人工核对，不等于已拒单或零成交。已受理的订单、网络或服务异常按 30 秒至 15 分钟退避，保留原 24 小时查询窗口。重启保留查单进度。任何状态都不会释放该场的防重复记录。
