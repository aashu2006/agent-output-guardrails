"""Offline queue worker. Run with python -m examples.production from the checkout."""
import asyncio
from collections import Counter

from pydantic import BaseModel

from agent_output_guardrails import Action, GuardrailEngine, PolicyConfig, ValidationItem


class SupportReply(BaseModel):
    message: str


async def process(engine: GuardrailEngine, items: list[ValidationItem]):
    decisions = await engine.avalidate_batch(items, concurrency=4)
    counts = Counter(code for decision in decisions for code in decision.reason_codes)
    outputs = [
        decision.output if decision.action in (Action.ALLOW, Action.MODIFY) else None
        for decision in decisions
    ]
    return outputs, counts


async def main():
    policy = PolicyConfig(custom_patterns=[r"\bCASE-[0-9]{6}\b"])
    items = [
        ValidationItem("We received CASE-123456."),
        ValidationItem('{"message":"Email support@example.org"}', schema=SupportReply),
        ValidationItem("invalid JSON", schema=SupportReply),
    ]
    async with GuardrailEngine(config=policy) as engine:
        outputs, counts = await process(engine, items)
    assert outputs == [
        "We received [REDACTED_CUSTOM].",
        '{"message":"Email [REDACTED_EMAIL]"}',
        None,
    ]
    print(dict(counts))


if __name__ == "__main__":
    asyncio.run(main())
