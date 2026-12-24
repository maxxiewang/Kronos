"""Parse final model answers without importing the market data clients."""
import json

MAX_REASON_CHARS = 300  # Prompt target, not a trading eligibility condition.
ERRORS = {
    "decision": "决策缺失或无效",
    "inconsistent bias and decision": "倾向缺失或与决策不符",
    "confidence": "置信度格式或范围错误",
    "missing reason": "缺少依据或依据为 null",
    "reason type": "依据不是字符串",
    "blank reason": "依据为空白",
}


def validate(raw):
    # Some gateways wrap an otherwise valid JSON object in one Markdown block.
    if isinstance(raw, str):
        lines = raw.strip().splitlines()
        if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
            raw = "\n".join(lines[1:-1])
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("decision") not in ("UP", "DOWN", "SKIP"):
        raise ValueError("decision")
    bias = data.get("bias")
    if bias not in ("UP", "DOWN") or data["decision"] not in (bias, "SKIP"):
        raise ValueError("inconsistent bias and decision")
    score = data.get("confidence")
    if score is not None and (type(score) is not int or not 0 <= score <= 100):
        raise ValueError("confidence")
    reason = data.get("reason")
    if reason is None:
        raise ValueError("missing reason")
    if not isinstance(reason, str):
        raise ValueError("reason type")
    if not reason.strip():
        raise ValueError("blank reason")
    return data["decision"], score, reason.strip(), bias


def historical_error(content):
    """Explain the legacy rejection without changing the original paper record."""
    try:
        reason = validate(content)[2]
    except (ValueError, TypeError) as exc:
        return ERRORS.get(str(exc))
    if len(reason) > MAX_REASON_CHARS:
        return f"依据共 {len(reason)} 字，超过旧版 {MAX_REASON_CHARS} 字限制。保留原异常记录。"
