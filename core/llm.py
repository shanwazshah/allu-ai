"""Thin LLM helpers shared by the pipeline (no UI framework dependency)."""

import traceback

from groq import Groq

from providers import AUX_MODEL


def aux_complete(router, prompt_text, max_tokens=200, span=None):
    """Small-model call used for query rewriting, agent decisions and judging.

    Runs on the cheap 8B model, which has a separate quota from the main
    generation model, so auxiliary reasoning never starves user answers.
    """
    for label, kind, key in router.providers:
        if kind != "groq":
            continue
        try:
            response = Groq(api_key=key).chat.completions.create(
                model=AUX_MODEL,
                temperature=0,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt_text}],
            )
            text = (response.choices[0].message.content or "").strip()
            if span is not None:
                span.record_llm(AUX_MODEL, prompt_text, text)
            return text
        except Exception:
            traceback.print_exc()
    return None
