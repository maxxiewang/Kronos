// Shared by the live cards and the historical snapshot dialog.
function add(parent, tag, text, cls) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (cls) el.className = cls;
    parent.append(el);
    return el;
}

// BUY notional in dollars. The feed stores ascending [price, shares] pairs.
function sweep(asks, budget, cap) {
    let spent = 0, shares = 0, worst = null;
    for (const [price, size] of asks) {
        if (price > cap || budget - spent < 1e-9) break;
        const take = Math.min(size, (budget - spent) / price);
        spent += take * price;
        shares += take;
        worst = price;
    }
    return {spent, shares, worst, average: shares ? spent / shares : null};
}

function showQuote(box, r) {
    const book = r.entry_book;
    const panel = add(box, "section", null, "quote");
    const header = add(panel, "header");
    add(header, "strong", "信号盘口 · 买" + direction(r.direction));
    if (!book) {
        add(panel, "div", r.entry_book_error ? "盘口拉取失败，无法估价" : "本场未记录盘口，无法估价", "muted");
        return;
    }
    if (book.fetched_at) add(header, "small", "拉取 " + when(book.fetched_at));
    const grid = add(panel, "div", null, "quote-grid");
    function metric(label, price) {
        const cell = add(grid, "div");
        add(cell, "small", label);
        add(cell, "b", price == null ? "—" : fmt(price * 100, 2) + "¢");
    }
    metric("买一", book.bid);
    metric("卖一", book.ask);
    const amount = $("budget").valueAsNumber;
    const cap = $("cap").value === "" ? 1 : $("cap").valueAsNumber / 100;
    const valid = amount > 0 && $("budget").validity.valid && $("cap").validity.valid;
    const fill = valid && book.asks ? sweep(book.asks, amount, cap) : null;
    metric("FAK 预估均价", fill?.average);
    if (!book.asks) {
        add(panel, "div", "旧记录没有卖盘深度，无法推算成交均价。", "muted");
        return;
    }
    if (!valid) {
        add(panel, "div", "请输入有效金额和最高买价。", "bad");
        return;
    }
    const partial = amount - fill.spent > 1e-9;
    const label = !fill.shares ? (book.asks.length ? "超出限价" : "暂无卖单") :
        partial ? "部分成交" : "全部成交";
    add(panel, "div", "试算 $" + fmt(amount) + " · " + (cap === 1 ? "不限价" : "限价 " + fmt(cap*100,1) + "¢") +
        " · " + label + " · " + fmt(fill.shares, 3) + " 份" +
        (fill.shares ? " · 最贵一档 " + fmt(fill.worst * 100, 2) + "¢" : "") +
        (partial ? " · 未用 $" + fmt(amount-fill.spent) : ""));
    add(panel, "small", "盘口时间 " + when(book.timestamp) +
        (r.signal_at ? " · 信号后 " + fmt(book.fetched_at-r.signal_at,1) + " 秒拉取" : "") +
        (fill.shares && fill.shares < book.min_size ? " · 低于盘口最小单量 " + book.min_size + " 份" : ""));
}

function marketLink(parent, r, compact = false) {
    const slug = r?.event_slug || r?.slug;
    if (!slug) return;
    const link = add(parent, "a", compact ? "市场 ↗" : "打开 Polymarket 场次 ↗", "market-link");
    link.href = "https://polymarket.com/event/" + encodeURIComponent(slug);
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.setAttribute("aria-label", r.strategy + " " + when(r.start) + " · 在新标签页打开 Polymarket");
    link.addEventListener("click", event => event.stopPropagation());
}

function report(box, key, r, status, fallback) {
    const gate = r?.gate || fallback;
    const top = add(box, "header");
    add(top, "h3", key + (r?.direction ? " · 看" + direction(r.direction) : ""));
    marketLink(top, r);
    const phase = r?.state || status.phase;
    box.dataset.action = ["entered","settled"].includes(phase) ? "entered" :
        ["skipped","skipped_settled"].includes(phase) ? "skipped" : "";
    add(top, "strong", phase === "entered" ? "已入场 · 模拟持仓" :
        phase === "settled" ? "已入场 · 已结算" : phases[phase] || phase || "等待后台", "decision");
    add(box, "div", r ? when(r.start) + " 至 " + when(r.end) : "暂无当前场次", "muted");
    const error = status.error || (r?.reason === "opening_failed" && r.opening_last_error);
    if (error) add(box, "p", error, "bad");
    if (r?.reason) add(box, "p", "判定 · " + (reason[r.reason] || r.reason), "decision");
    if (r?.direction) showQuote(box, r);
    if (r?.winner) add(box, "p", "官方结果 · " + direction(r.winner) +
        (r.direction ? (r.direction === r.winner ? " · 方向命中" : " · 方向未中") : "") +
        (r.entered ? " · " + money(r.pnl) : " · 未入场"));
    if (r?.models) {
        add(box, "p", "上一根收盘价 " + fmt(r.reference_price) + " USDT　·　开盘后 " +
            (r.opening_delay_seconds ?? "—") + " 秒生成信号", "muted");
        for (const name of ["mini", "small", "base"]) {
            const m = r.models[name];
            if (!m) continue;
            const line = add(box, "div", null, "vote");
            add(line, "strong", name[0].toUpperCase() + name.slice(1) + " " + direction(m.direction));
            const bar = add(line, "div", null, "track");
            for (const n of [m.up, m.down]) add(bar, "i").style.width = n / 30 * 100 + "%";
            add(line, "span", "涨 " + m.up + "　跌 " + m.down + "　平 " + (30-m.up-m.down));
        }
    }
    function line(label, value, cls) {
        const item = add(box, "div", null, "line");
        add(item, "span", label);
        add(item, "span", value, cls);
    }
    if (r?.unanimous != null) line("三模型同向", r.unanimous ? "一致" : "分歧", r.unanimous ? "positive" : "bad");
    if (!gate) {
        add(box, "p", "暂无门槛记录", "muted");
        return;
    }
    if (!r?.gate) add(box, "p", "最新校准记录 · 尚未用于本场", "muted");
    if (!gate.enabled) add(box, "p", "本期无合格门槛，暂停入场", "bad");
    function check(label, value, limit, format, free) {
        const active = r?.gate && gate.enabled && value != null && !free && limit != null;
        const passed = value >= limit;
        line(label, format(value) + "　" + (free ? "不限" : "门槛 " + format(limit)) +
            (active ? (passed ? " · 通过" : " · 未过") : ""),
            active ? (passed ? "positive" : "bad") : "");
    }
    check("中位票数", r?.votes, gate.votes, v => fmt(v, 0), gate.votes === 0);
    check("Q20", r?.q20, gate.q20, v => fmt(v, 3), gate.q20 == null);
    check("预测幅度", r?.anchor_median_pct, gate.magnitude_pct, pct, false);
    const n = gate.calibration_entries;
    add(box, "p", (gate.source === "historical_wfo" ? "历史校准" : "滚动校准") +
        " · " + (gate.magnitude_mode === "fixed" ? "固定幅度" : "动态幅度") +
        " · 校准命中 " + (n ? gate.calibration_hits + "/" + n + "（" +
        fmt(100 * gate.calibration_hits / n, 1) + "%）" : "—") +
        (gate.wilson_lower == null ? "" : " · Wilson 下限 " + fmt(100 * gate.wilson_lower, 1) + "%"), "muted");
    add(box, "div", "适用期 " + when(gate.start) + " 至 " + when(gate.end), "muted");
}

function resetTrial() {
    $("threshold").value = cached?.gates[$("period").value]?.magnitude_pct ?? "";
    compareTrial();
}

function compareTrial() {
    const box = $("comparison");
    empty(box);
    if (!cached) return;
    const cutoff = $("threshold").valueAsNumber;
    if (!Number.isFinite(cutoff) || cutoff < 0) {
        box.textContent = "请输入非负幅度，0.20 表示 0.20%。";
        return;
    }
    const sample = cached.rounds.filter(r => r.strategy === $("period").value &&
        r.done && r.winner && r.direction && r.gate?.enabled && r.anchor_median_pct != null &&
        ["passed", "models_disagree", "votes_below_threshold", "q20_below_threshold",
         "magnitude_below_threshold"].includes(r.reason));
    if (!sample.length) {
        box.textContent = "暂无符合条件的已结算场次。";
        return;
    }
    // Only these two reasons reached the magnitude check in entry_reason().
    const original = sample.filter(r => r.entered);
    const trial = sample.filter(r => ["passed", "magnitude_below_threshold"].includes(r.reason)
        && r.anchor_median_pct >= cutoff);
    const pair = add(box, "div", null, "pair");
    for (const [label, entries] of [["原规则", original], ["试算", trial]]) {
        const card = add(pair, "article");
        const hits = entries.filter(r => r.direction === r.winner).length;
        add(card, "b", label + " · 入场 " + entries.length + " / " + sample.length);
        add(card, "div", "出手率 " + fmt(100 * entries.length / sample.length, 1) +
            "%　命中 " + hits + " 场　命中率 " + (entries.length ? fmt(100 * hits / entries.length, 1) + "%" : "—"));
    }
    const changes = sample.filter(r => Boolean(r.entered) !== trial.includes(r));
    add(box, "p", changes.length ? changes.length + " 场判定发生变化" : "入场场次没有变化");
    for (const r of changes) add(box, "div", (r.entered ? "移除" : "新增") + " · " + when(r.start) +
        " · " + pct(r.anchor_median_pct) + " · 看" + direction(r.direction) + " / 实际" + direction(r.winner));
}

function renderReports(data) {
    empty($("current"));
    for (const key of keys) {
        const r = data.rounds.find(r => r.strategy === key && r.start <= data.now && r.end > data.now);
        report(add($("current"), "article", null, "panel report"), key, r, data.strategies[key] || {}, data.gates[key]);
    }
    compareTrial();
    renderHistory(data);
}

const historyPageSize = 20;
let historyPage = 1;

function renderHistory(data) {
    const history = $("history");
    const strategy = $("filter").value;
    const records = data.rounds.filter(r => !strategy || r.strategy === strategy);
    const pageCount = Math.max(1, Math.ceil(records.length / historyPageSize));
    historyPage = Math.max(1, Math.min(historyPage, pageCount));
    const pageLabel = records.length
        ? `共 ${records.length} 条 · 每页 ${historyPageSize} 条 · 第 ${historyPage} / ${pageCount} 页`
        : `共 0 条 · 每页 ${historyPageSize} 条`;
    if ($("history-page").textContent !== pageLabel) $("history-page").textContent = pageLabel;
    $("history-prev").disabled = historyPage === 1;
    $("history-next").disabled = historyPage === pageCount;
    const offset = (historyPage - 1) * historyPageSize;
    const visible = records.slice(offset, offset + historyPageSize);
    // Preserve focused buttons during polling.
    const signature = JSON.stringify(visible);
    if (signature === renderHistory.last) return;
    renderHistory.last = signature;
    empty(history);
    if (!records.length) add(add(history, "tr"), "td", "暂无模拟记录", "muted").colSpan = 10;
    for (const r of visible) {
        const tr = row(history, ["", r.strategy, when(r.start), direction(r.direction), signalText(r),
            pct(r.anchor_median_pct), pct(r.gate?.magnitude_pct), direction(r.winner),
            reason[r.reason] || phases[r.state], money(r.pnl)]);
        if (["Up", "Down"].includes(r.winner) && r.direction === r.winner) {
            const hit = add(tr.cells[3], "span", "✓", "history-hit");
            hit.title = "方向命中";
            hit.setAttribute("role", "img");
            hit.setAttribute("aria-label", "方向命中");
        }
        const button = add(tr.cells[0], "button", "详情");
        button.setAttribute("aria-label", r.strategy + " " + when(r.start) + " 详情");
        marketLink(tr.cells[0], r, true);
        tr.classList.add("review-row");
        tr.onclick = () => {
            empty($("detail"));
            report($("detail"), r.strategy, r, {});
            $("review").showModal();
        };
    }
}
