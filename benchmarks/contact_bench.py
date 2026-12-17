"""One local PII adapter per process. Only synthetic inputs and aggregate metrics."""
import argparse
from collections import Counter
from importlib.metadata import version
from importlib.util import find_spec
import json
import os
import re
import sys
from time import perf_counter
from unittest.mock import patch

from benchmarks.contact_cases import (
    AUDIT, AUDIT_CONTROLS, CONTACTS, CONTROLS, FOLLOWUP, FOLLOWUP_CONTROLS,
    HOLDOUT, HOLDOUT_CONTROLS, NAMES,
)
from benchmarks.latency_bench import percentile

ENTITIES = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER"]
MASK = re.compile(r"(?:<(?:PERSON|EMAIL_ADDRESS|PHONE_NUMBER)>|"
                  r"\[(?:PERSON_NAME|REDACTED_(?:PERSON|EMAIL(?:_ADDRESS)?|PHONE(?:_NUMBER)?)(?:_\d+)?)\])+")
PACKAGES = {
    "sdk": "en-core-web-sm", "presidio": "presidio-analyzer",
    "guardrails": "guardrails-ai-detect-pii", "llm-guard": "llm-guard",
    "multilingual": "xx-ent-wiki-sm",
}


def adapter(name, names_only):
    entities = ENTITIES[:1] if names_only else ENTITIES.copy()
    if name == "sdk":
        from agent_output_guardrails import PIIScanner
        scanner = PIIScanner(["person_name"] if names_only else ["person_name", "email", "phone"])

        def redact(text):
            result = scanner.check(text)
            if result.error:
                raise RuntimeError("SDK scanner failed")
            return result.transformed_output if result.transformed_output is not None else text
        return redact

    if name == "multilingual":
        import xx_ent_wiki_sm
        model = xx_ent_wiki_sm.load()

        def redact(text):
            with model.memory_zone():
                for ent in reversed(model(text).ents):
                    if ent.label_ == "PER":
                        text = text[:ent.start_char] + "<PERSON>" + text[ent.end_char:]
            return text
        return redact

    # Presidio normally refreshes the suffix list over HTTP on first email.
    import tldextract
    tldextract.extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
    if name == "llm-guard":
        import structlog
        from llm_guard.input_scanners.anonymize import Anonymize
        from llm_guard.vault import Vault
        structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(40))
        vault = Vault()
        # Restrict setup to the configured English pipeline. Otherwise 0.3.16
        # downloads unused language models at construction even in offline mode.
        with patch("llm_guard.input_scanners.anonymize.ALL_SUPPORTED_LANGUAGES", ["en"]):
            scanner = Anonymize(vault, entity_types=entities)

        def redact(text):
            try:
                return scanner.scan(text)[0]
            finally:
                vault.get().clear()
        return redact

    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import SpacyNlpEngine
    from presidio_anonymizer import AnonymizerEngine
    nlp = SpacyNlpEngine(models=[{"lang_code": "en", "model_name": "en_core_web_sm"}])
    analyzer = AnalyzerEngine(nlp_engine=nlp)
    if name == "guardrails":
        # Its document utilities try to fetch punkt at import. Whole-text
        # validation here never calls the streaming sentence splitter.
        with patch("nltk.download", return_value=False):
            from guardrails_ai.detect_pii.main import DetectPII
        # DetectPII constructs a default large Presidio model internally. Supply
        # the same small model as the standalone run only during construction.
        with patch("guardrails_ai.detect_pii.main.AnalyzerEngine", return_value=analyzer):
            validator = DetectPII(pii_entities=entities, use_local=True)

        def redact(text):
            result = validator.validate(text, {})
            if result.outcome == "pass":
                return text
            if not isinstance(result.fix_value, str):
                raise RuntimeError("DetectPII did not provide a redaction")
            return result.fix_value
        return redact

    anonymizer = AnonymizerEngine()

    def redact(text):
        results = analyzer.analyze(text=text, entities=entities, language="en")
        return anonymizer.anonymize(text=text, analyzer_results=results).text
    return redact


def cases(names_only, followup=False, holdout=False, audit=False):
    groups = NAMES if names_only else {**NAMES, **CONTACTS}
    controls = CONTROLS
    if followup:
        groups, controls = FOLLOWUP, FOLLOWUP_CONTROLS
    elif holdout:
        groups, controls = HOLDOUT, HOLDOUT_CONTROLS
    elif audit:
        groups, controls = AUDIT, AUDIT_CONTROLS
    for group, items in groups.items():
        for template, target in items:
            yield group, template.format(target), template.format("{}")
    for text in controls:
        yield "clean", text, text


def score(rows, outputs):
    counts = Counter()
    hits = Counter()
    for (group, text, expected), output in zip(rows, outputs, strict=True):
        exact = MASK.sub("{}", output) == expected
        if group == "clean":
            counts["tn" if output == text else "fp"] += 1
        elif exact:
            counts["tp"] += 1
            hits[group] += 1
        else:
            counts["fn"] += 1
            counts["fp"] += int(output != text)
    tp = counts["tp"]
    return dict(counts=counts, hits=hits,
                precision=tp / (tp + counts["fp"]) if tp + counts["fp"] else None,
                recall=tp / (tp + counts["fn"]) if tp + counts["fn"] else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter", choices=PACKAGES)
    parser.add_argument("--names-only", action="store_true")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--audit", action="store_true")
    split.add_argument("--holdout", action="store_true")
    split.add_argument("--followup", action="store_true", help="Use the separate name-only sample")
    args = parser.parse_args()
    if args.followup or args.holdout or args.audit:
        args.names_only = True
    if args.adapter == "multilingual" and not args.names_only:
        parser.error("multilingual supports --names-only")
    os.environ.update(HF_HUB_OFFLINE="1", LITELLM_LOCAL_MODEL_COST_MAP="True",
                      OTEL_SDK_DISABLED="true", DO_NOT_TRACK="1")
    if args.adapter != "multilingual" and find_spec("en_core_web_sm") is None:
        parser.error("Install en_core_web_sm first. See docs/BENCHMARKS.md.")
    if args.adapter == "sdk" and find_spec("anyascii") is None:
        parser.error("Install the ner extra for the transliteration comparison.")
    rows = list(cases(args.names_only, args.followup, args.holdout, args.audit))
    start = perf_counter()
    redact = adapter(args.adapter, args.names_only)
    for sample in ("Hello.", "Call Priya Sharma.", "Email demo@example.org."):
        redact(sample)
    startup = perf_counter() - start
    timings = []
    outputs = []
    for _, text, _ in rows:
        start = perf_counter()
        output = redact(text)
        timings.append((perf_counter() - start) * 1000)
        outputs.append(output)
    timings.sort()
    report = score(rows, outputs)
    if sys.platform in ("darwin", "linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["peak_mib"] = round(peak / (2**20 if sys.platform == "darwin" else 1024), 1)
    print(json.dumps(dict(report, adapter=args.adapter, package=PACKAGES[args.adapter],
                          version=version(PACKAGES[args.adapter]),
                          samples=len(rows), startup_s=round(startup, 2),
                          p50_ms=round(percentile(timings, .5), 3),
                          p95_ms=round(percentile(timings, .95), 3))))


if __name__ == "__main__":
    main()
