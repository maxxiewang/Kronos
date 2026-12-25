# Predict.fun BTC 1H 独立执行器

仅使用 DeepSeek Flash、GLM Flash 与 GPT-6.2-sol 在 Polymarket BTC 1H 同一场的有效 decision。三者同为 UP 或同为 DOWN 才执行。任一 SKIP、缺失、异常、超时、方向分歧均无订单。无需新增模型请求。两家判定价格可能不同，Predict.fun 按该场 Binance BTC/USDT 现货 1H 规则结算。

按起止时间、币种、规则、交易状态及结果代币核对 Predict.fun Legacy 合约。仅买入。每小时至多提交一次，金额固定为 1 USDT。签名份额按最差可接受价格向上取整，最大单价 80¢，80¢ 时对应 1.25 份。仅使用不超过 80¢ 的深度；首次有效快照无合格卖盘就放弃整场。未成交部分立即取消。允许部分成交意味着实际收到可能不到 1 份，买入手续费也可能减少实收份额。无自动补单、卖出、赎回或授权。全天最多提交 24 USDT 买单。

## 准备

将 nas/predict-live.compose.yaml 与 nas/predict.env.example 放到 NAS 上原 compose.yaml 同级。使用包含 nas.predict_live 和 SDK 的新版 GHCR 镜像，原业务容器不必重建。执行器独立项目，只读挂载 outputs/llm，另写 outputs/predict-live。不要同时运行使用不同账本的副本，重启或升级保留账本。

```sh
umask 077
mkdir -p predict-secrets outputs/predict-live
test -f predict.env || cp predict.env.example predict.env
chmod 600 predict.env
chmod 700 predict-secrets
```

执行器通过外部 Docker 网络 `hermes-network` 访问 `http://mihomo:7890`。合并部署时将执行器的代理环境变量和 networks 一并复制，已有的顶层 mihomo 网络定义可复用。代理环境变量也可能影响 RPC。更改 Compose 后只需重建执行器容器，无需更新镜像。预演时可在容器内检查代理选择和公开接口连通性，预期输出为 True 和 200。此检查不验证交易权限。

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

日志中的 SUBMISSION_UNKNOWN 是提交前持久化的防重复记录。提交失败时查看 POST /orders 的 HTTP 状态与 error 字段。查单的 GET /orders/{hash} 是另一次请求，404 不能说明原始 POST 失败的原因。明确拒绝显示 REJECTED 加平台错误码。提交不确定时继续按哈希查询，不重发。不要删除账本。

仅在含有 --check-order 的新版镜像中，使用以下命令单次认证并查询后退出。旧镜像会忽略参数并启动交易循环，务必保留前置检查。将 ORDER_HASH 设置为完整 0x 开头的订单哈希。

```sh
docker compose exec -T predict-executor sh -c 'grep -q -- "--check-order" /app/nas/predict_live.py && python -m nas.predict_live --check-order "$1"' sh "$ORDER_HASH"
```

合并部署在现有 compose.yaml 时直接运行。独立部署时在 docker compose 后加 -f predict-live.compose.yaml。

未确认提交且连续三次查单返回 HTTP 404 和 not_found 时，标为 CHECK_MANUALLY 并暂停自动查询。这表示需要人工核对，不等于已拒单或零成交。已受理的订单、网络或服务异常按 30 秒至 15 分钟退避，保留原 24 小时查询窗口。重启保留查单进度。任何状态都不会释放该场的防重复记录。
