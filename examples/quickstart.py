"""Check structured model replies locally. No API key or model download needed."""

from pydantic import BaseModel

from agent_output_guardrails import GuardrailEngine


class Reply(BaseModel):
    message: str


def customer_reply(engine: GuardrailEngine, model_output: str) -> str:
    decision = engine.validate(model_output)
    if decision.output is None:
        return "Answer unavailable."
    return Reply.model_validate_json(decision.output).message


if __name__ == "__main__":
    with GuardrailEngine(schema=Reply) as engine:
        for answer in (
            '{"message": "Your refund is on the way."}',
            '{"message": "Email alex@example.com for help."}',
            '{"wrong_field": "This should never reach the customer."}',
        ):
            print(customer_reply(engine, answer))
