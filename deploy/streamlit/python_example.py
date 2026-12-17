"""Build a runnable example from validation settings, without the submitted text."""

import json

from agent_output_guardrails import PolicyConfig, build_model
from agent_output_guardrails.schema_builder import sample_instance


CORE_INSTALL = "python -m pip install agent-output-guardrails"
ML_INSTALL = 'python -m pip install "agent-output-guardrails[ml]"'


def python_example(config: PolicyConfig, schema_text: str | None, has_source: bool) -> tuple[str, str]:
    """Return the install command and Python code for the last validation."""
    checks = [name for name in config.enabled if name != "schema" or schema_text is not None]
    needs_ml = "groundedness" in checks or "toxicity" in checks
    install = ML_INSTALL if needs_ml else CORE_INSTALL
    names = "person_name" in config.pii_categories
    if set(config.pii_categories).difference(PolicyConfig().pii_categories):
        extras = [key for key, enabled in (("ml", needs_ml), ("ner", names)) if enabled]
        suffix = f"[{','.join(extras)}]" if extras else ""
        install = f'python -m pip install "agent-output-guardrails{suffix}>=2.1.0"'
        if {"address", "dob", "customer_id", "employee_id"}.intersection(config.pii_categories):
            install = f'# From the repository root (unreleased SDK)\npython -m pip install ".{suffix}"'
        if names:
            install += "\npython -m spacy download en_core_web_sm"
    imports = "from agent_output_guardrails import GuardrailEngine, PolicyConfig"
    args = "config=config"
    setup = []
    source_check = "groundedness" in checks
    if schema_text is not None:
        imports += ", build_model"
        args = "schema=schema, config=config"
        # Quote the spec as data, even when enum values contain Python syntax.
        setup.append(f"schema = build_model({schema_text.strip()!r})")
        answer = json.dumps(sample_instance(build_model(schema_text)), ensure_ascii=False)
    elif source_check and has_source:
        answer = "Refunds take 90 days."
    else:
        answer = "Email me at alex@example.com"

    options = config.model_dump(exclude_defaults=True, exclude={"enabled"})
    if not source_check:
        options.pop("groundedness_on_missing_source", None)
    settings = [f"    enabled={checks!r},"]
    settings.extend(f"    {name}={value!r}," for name, value in options.items())
    inputs = [f"answer = {answer!r}"]
    call = "answer"
    if source_check:
        source = "Refunds take 7 days." if has_source else None
        inputs.append(f"source = {source!r}")
        call += ", source=source"

    code = "\n".join([
        imports, "",
        *setup,
        "config = PolicyConfig(", *settings, ")", "",
        "# Replace the sample data with your own.",
        *inputs, "",
        f"with GuardrailEngine({args}) as engine:",
        f"    decision = engine.validate({call})", "",
        'print(decision.output if decision.output is not None else "Answer unavailable.")',
    ])
    return install, code
