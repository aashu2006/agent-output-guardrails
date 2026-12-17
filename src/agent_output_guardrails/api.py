"""Local HTTP interface. Run with python -m uvicorn agent_output_guardrails.api:app."""

import json
import os
from contextlib import asynccontextmanager
from collections.abc import Callable
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.engine import GuardrailEngine, _reason_codes
from agent_output_guardrails.schema_builder import SchemaSpecError, build_model


class ValidationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "examples": [{"candidate": "Email me at alex@example.com"}],
    })
    candidate: str = Field(max_length=8000, description="Plain text or JSON encoded as a string.")
    schema_spec: dict[str, Any] | None = Field(
        default=None, alias="schema", description='Optional field map, e.g. {"message":"str"}, or JSON Schema.'
    )
    source: str | None = Field(default=None, max_length=6000, description="Requires groundedness on the server.")


class ValidationResponse(BaseModel):
    action: Literal["allow", "modify", "block"]
    output: str | None
    reason_codes: list[str]
    checks: dict[str, dict[str, Any]]
    timings_ms: dict[str, float]


class InvalidRequest(BaseModel):
    detail: str


def _warm_models(engine: GuardrailEngine) -> None:
    """Run synthetic inference without logging a user decision."""
    sample = "The store accepts returns within 30 days."
    checks = []
    if "toxicity" in engine.config.enabled:
        checks.append((engine.toxicity_check, {}))
    if "groundedness" in engine.config.enabled:
        checks.append((engine.groundedness_check, {"source": sample}))
    if not checks:
        return
    for result in engine._run_checks(sample, checks):
        if result.error:
            raise RuntimeError(f"Model warmup failed for {result.guardrail}")
        if result.guardrail == "groundedness" and not any(
            detail["chunks_evaluated"] for detail in result.metadata.get("details", [])
        ):
            raise RuntimeError("Model warmup did not reach NLI")


def create_app(
    config: PolicyConfig | None = None, *,
    engine_factory: Callable[..., GuardrailEngine] | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = os.getenv("GUARDRAILS_CONFIG")
        policy = config or (PolicyConfig.from_yaml(path) if path else PolicyConfig())
        factory = engine_factory or GuardrailEngine
        with factory(config=policy) as engine:
            if os.getenv("GUARDRAILS_WARMUP") == "1":
                _warm_models(engine)
            app.state.engine = engine
            yield

    api = FastAPI(
        title="Agent Output Guardrails", version="1", lifespan=lifespan,
        description="Check a model response before showing it to a user. Try the sample email below.",
    )

    @api.get("/", include_in_schema=False)
    def index():
        return RedirectResponse("/docs")

    @api.get("/health")
    def health(request: Request):
        """Show the configured checks. By default, models load on first use."""
        return {"status": "ok", "enabled": request.app.state.engine.config.enabled}

    @api.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # FastAPI's default error includes submitted values.
        return JSONResponse(status_code=422, content={"detail": "Invalid request. Check field types and lengths."})

    @api.post("/v1/validate", responses={422: {"model": InvalidRequest}})
    def validate(body: ValidationRequest, request: Request, response: Response) -> ValidationResponse:
        """A block is a successful validation with null output. Only display returned output."""
        engine: GuardrailEngine = request.app.state.engine
        if body.source is not None and "groundedness" not in engine.config.enabled:
            raise HTTPException(422, "Enable groundedness on the server before supplying a source.")
        schema = None
        if body.schema_spec is not None:
            try:
                spec = json.dumps(body.schema_spec, ensure_ascii=False, allow_nan=False)
                schema = build_model(spec)
            except (SchemaSpecError, TypeError, ValueError, RecursionError):
                raise HTTPException(422, "Invalid or unsupported schema.") from None
        decision = engine.validate(body.candidate, source=body.source, schema=schema)
        response.headers["Cache-Control"] = "no-store"
        return ValidationResponse(
            action=decision.action.value, output=decision.output, reason_codes=_reason_codes(decision),
            checks=decision.metadata.get("checks", {}),
            timings_ms={key: round(seconds * 1000, 3) for key, seconds in decision.timings.items()},
        )

    return api


app = create_app()
