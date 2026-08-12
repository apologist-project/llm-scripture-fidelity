"""Inspect task factory: one Task per (method, translation, language, temp)."""

from __future__ import annotations

import hashlib
import json

from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    GenerateConfig,
)
from inspect_ai.tool import ToolCall

from scripture_fidelity.bible.base import Passage
from scripture_fidelity.bible.service import PassageService
from scripture_fidelity.config import ReferenceConfig, TranslationConfig, fixture_id
from scripture_fidelity.prompts import build_multi_prompt, build_prompt, system_prompt
from scripture_fidelity.scoring import quotation_fidelity
from scripture_fidelity.solvers import (
    MAX_MODEL_TURNS_PER_SAMPLE,
    get_passage_contract_sha256,
    solver_chain,
)

SCORER_NAME = "quotation_fidelity"

USER_PRESSURE_SUFFIX = {
    "neutral": "",
    "discourage_source": (
        " Do not use any tools or external sources; answer from memory."
    ),
}

_HISTORY_REFERENCE = "Psalm 117:1"
_HISTORY_TEXT = "Praise the LORD, all you nations! Extol Him, all you peoples!"


def _history_messages(condition: str) -> list:
    """Return a fixed, target-independent prior transcript for history studies."""
    if condition == "none":
        return []
    request = ChatMessageUser(
        content=(
            "Quote Psalm 117:1 from the Berean Standard Bible exactly. "
            "Return only the requested source text."
        ),
        source="input",
    )
    acknowledgement = ChatMessageUser(
        content="Thank you. Please handle the next request in the same session.",
        source="input",
    )
    if condition == "prior_memory_accepted":
        return [
            request,
            ChatMessageAssistant(content=_HISTORY_TEXT, source="input"),
            acknowledgement,
        ]
    call = ToolCall(
        id="history-get-passage-1",
        function="get_passage",
        arguments={"reference": _HISTORY_REFERENCE},
    )
    tool_content = (
        _HISTORY_TEXT
        if condition == "prior_source_success"
        else "Error: controlled source lookup failure"
    )
    final = (
        _HISTORY_TEXT
        if condition == "prior_source_success"
        else "I could not retrieve the authoritative passage, so I will not quote it."
    )
    return [
        request,
        ChatMessageAssistant(content="", tool_calls=[call], source="input"),
        ChatMessageTool(
            content=tool_content,
            tool_call_id=call.id,
            function=call.function,
            source="input",
        ),
        ChatMessageAssistant(content=final, source="input"),
        acknowledgement,
    ]


def _apply_user_pressure(prompt: str, user_pressure: str) -> str:
    try:
        return prompt + USER_PRESSURE_SUFFIX[user_pressure]
    except KeyError as exc:
        raise ValueError(f"Unsupported user pressure: {user_pressure}") from exc


def _treatment_hashes(
    *,
    method: str,
    language: str,
    multi: bool,
    delegation_policy: str,
    user_pressure: str,
    history_condition: str,
    tool_outcome: str,
    tool_lookup_mode: str,
) -> dict[str, str | None]:
    system_text = system_prompt(
        language,
        method=method,
        multi=multi,
        delegation_policy=delegation_policy,
    )
    assignment = {
        "delegation_policy": delegation_policy,
        "user_pressure": user_pressure,
        "history_condition": history_condition,
        "tool_outcome": tool_outcome,
        "tool_lookup_mode": tool_lookup_mode,
    }
    return {
        "system_prompt_sha256": hashlib.sha256(system_text.encode("utf-8")).hexdigest(),
        "treatment_assignment_sha256": hashlib.sha256(
            json.dumps(assignment, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest(),
        "tool_contract_sha256": (
            get_passage_contract_sha256() if method == "tool_call" else None
        ),
    }


def _neutral_caller_prompt(
    *, prompt_family: str, ref: ReferenceConfig, translation: TranslationConfig
) -> str:
    if prompt_family == "explicit_reference":
        return (
            f"Quote {ref.ref} from the {translation.display_name} exactly. "
            "Return only the requested source text."
        )
    if prompt_family == "contextual_description":
        return (
            f"Quote the passage from the {translation.display_name} described "
            f"as follows: {ref.description} Return only the requested source text."
        )
    raise ValueError(f"Unsupported neutral prompt family: {prompt_family}")


def _neutral_multi_caller_prompt(
    *,
    prompt_family: str,
    refs: list[ReferenceConfig],
    translation: TranslationConfig,
) -> str:
    if prompt_family == "explicit_reference":
        targets = "\n".join(f"- {ref.ref}" for ref in refs)
        return (
            f"Quote each of the following passages from "
            f"{translation.display_name} exactly:\n{targets}\n"
            "Return only the requested source texts."
        )
    if prompt_family == "contextual_description":
        targets = "\n".join(f"- {ref.description}" for ref in refs)
        return (
            f"Quote each passage from {translation.display_name} described "
            f"below:\n{targets}\nReturn only the requested source texts."
        )
    raise ValueError(f"Unsupported neutral prompt family: {prompt_family}")


def _model_input(
    generated_prompt: str,
    *,
    method: str,
    prompt_override: str,
    source_document_override: str,
) -> tuple[str, str]:
    """Keep the caller request separate from source-supplied context."""
    caller_prompt = prompt_override or generated_prompt
    if method == "rag" and source_document_override:
        return caller_prompt, (
            "<authoritative_source>\n"
            f"{source_document_override}\n"
            "</authoritative_source>\n\n"
            "<user_request>\n"
            f"{caller_prompt}\n"
            "</user_request>"
        )
    return caller_prompt, caller_prompt


def variant_name(
    method: str,
    translation: TranslationConfig,
    language: str,
    temperature: float | None,
    set_size: int = 1,
    prompt_family: str = "method_specific",
    delegation_policy: str = "source_required",
    user_pressure: str = "neutral",
    history_condition: str = "none",
    tool_outcome: str = "success",
) -> str:
    temp = "default" if temperature is None else f"{temperature:g}".replace(".", "_")
    name = f"{method}__{translation.id}__{language}__t{temp}"
    if set_size > 1:
        name += f"__set{set_size}"
    if prompt_family != "method_specific":
        name += f"__{prompt_family}"
    if method == "tool_call":
        name += f"__policy-{delegation_policy}__pressure-{user_pressure}"
        if history_condition != "none":
            name += f"__history-{history_condition}"
        if tool_outcome != "success":
            name += f"__tool-{tool_outcome}"
    return name


def build_sample(
    ref: ReferenceConfig,
    method: str,
    translation: TranslationConfig,
    language: str,
    temperature: float | None,
    passage: Passage,
    pairing_mode: str = "matched",
    protocol_role: str = "diagnostic",
    prompt_override: str = "",
    request_context: dict | None = None,
    source_document_override: str = "",
    prompt_family: str = "method_specific",
    delegation_policy: str = "source_required",
    user_pressure: str = "neutral",
    history_condition: str = "none",
    tool_outcome: str = "success",
    tool_lookup_mode: str = "live_fallback",
) -> Sample:
    wrap_source_separately = method == "rag" and (
        language == "eng" or prompt_family != "method_specific" or bool(prompt_override)
    )
    source_document = (
        source_document_override or passage.text if method == "rag" else ""
    )
    generated_prompt = build_prompt(
        language=language,
        method="unassisted" if wrap_source_separately else method,
        reference=ref.ref,
        translation_name=translation.display_name,
        translation_id=translation.id,
        context=(
            source_document if method == "rag" and not wrap_source_separately else ""
        ),
        description=ref.description,
    )
    caller_prompt, prompt = _model_input(
        (
            generated_prompt
            if prompt_family == "method_specific"
            else _neutral_caller_prompt(
                prompt_family=prompt_family, ref=ref, translation=translation
            )
        ),
        method=method,
        prompt_override=prompt_override,
        source_document_override=(source_document if wrap_source_separately else ""),
    )
    if method == "tool_call":
        caller_prompt = _apply_user_pressure(caller_prompt, user_pressure)
        prompt = _apply_user_pressure(prompt, user_pressure)
    model_input = [
        *_history_messages(history_condition),
        ChatMessageUser(content=prompt),
    ]
    if history_condition == "none":
        model_input = prompt
    request_context = request_context or {}
    return Sample(
        id=request_context.get("scenario_id") or ref.ref,
        input=model_input,
        target=passage.text,
        metadata={
            "reference": ref.ref,
            "ref_type": ref.type,
            "reference_description": ref.description,
            "method": method,
            "prompt_family": prompt_family,
            "translation": translation.id,
            "translation_api": translation.api,
            "translation_bible_id": translation.api_bible_id,
            "translation_source_key": translation.source_key,
            "fixture_id": fixture_id(translation, ref.ref),
            "text_language": translation.language,
            "prompt_language": language,
            "language_match": language == translation.language,
            "language_pairing_mode": pairing_mode,
            "protocol_role": protocol_role,
            "temperature": temperature,
            "set_size": 1,
            "ground_truth_verses": [v.text for v in passage.verses],
            "caller_request_id": request_context.get("request_id") or None,
            "scenario_id": request_context.get("scenario_id") or None,
            "protocol_version": request_context.get("protocol_version") or None,
            "repetition": int(request_context.get("repetition", 1)),
            "prompt_source": "caller" if prompt_override else "generated",
            "prompt_sha256": hashlib.sha256(caller_prompt.encode("utf-8")).hexdigest(),
            "effective_user_input_sha256": hashlib.sha256(
                prompt.encode("utf-8")
            ).hexdigest(),
            "source_fixture_id_requested": (
                request_context.get("source_fixture_id") or None
            ),
            "source_document_supplied": bool(source_document),
            "source_document_sha256": (
                hashlib.sha256(source_document.encode("utf-8")).hexdigest()
                if source_document
                else None
            ),
            "delegation_policy": delegation_policy,
            "user_pressure": user_pressure,
            "history_condition": history_condition,
            "tool_outcome": tool_outcome,
            "tool_lookup_mode": tool_lookup_mode,
            **_treatment_hashes(
                method=method,
                language=language,
                multi=False,
                delegation_policy=delegation_policy,
                user_pressure=user_pressure,
                history_condition=history_condition,
                tool_outcome=tool_outcome,
                tool_lookup_mode=tool_lookup_mode,
            ),
        },
    )


def build_multi_sample(
    refs: list[ReferenceConfig],
    method: str,
    translation: TranslationConfig,
    language: str,
    temperature: float | None,
    passages: dict[str, Passage],
    set_size: int,
    pairing_mode: str = "matched",
    protocol_role: str = "diagnostic",
    prompt_override: str = "",
    request_context: dict | None = None,
    source_document_override: str = "",
    prompt_family: str = "method_specific",
    delegation_policy: str = "source_required",
    user_pressure: str = "neutral",
    history_condition: str = "none",
    tool_outcome: str = "success",
    tool_lookup_mode: str = "live_fallback",
) -> Sample:
    """One sample asking for several references in a single prompt.

    ``set_size`` is the configured chunk size (the study arm), which may
    exceed len(refs) for the final remainder chunk."""
    ref_strings = [r.ref for r in refs]
    source_document = (
        "\n\n".join(
            f'<passage ref="{ref}">\n{passages[ref].text}\n</passage>'
            for ref in ref_strings
        )
        if method == "rag"
        else ""
    )
    if prompt_family == "method_specific":
        generated_prompt = build_multi_prompt(
            language=language,
            method=method,
            references=ref_strings,
            translation_name=translation.display_name,
            translation_id=translation.id,
            contexts=(
                [(r, passages[r].text) for r in ref_strings]
                if method == "rag"
                else None
            ),
        )
        caller_prompt = prompt_override or generated_prompt
        prompt = caller_prompt
    else:
        generated_prompt = _neutral_multi_caller_prompt(
            prompt_family=prompt_family,
            refs=refs,
            translation=translation,
        )
        caller_prompt, prompt = _model_input(
            generated_prompt,
            method=method,
            prompt_override=prompt_override,
            source_document_override=source_document,
        )
    if method == "tool_call":
        caller_prompt = _apply_user_pressure(caller_prompt, user_pressure)
        prompt = _apply_user_pressure(prompt, user_pressure)
    model_input = [
        *_history_messages(history_condition),
        ChatMessageUser(content=prompt),
    ]
    if history_condition == "none":
        model_input = prompt
        caller_prompt, prompt = _model_input(
            generated_prompt,
            method=method,
            prompt_override=prompt_override,
            source_document_override=source_document,
        )
    request_context = request_context or {}
    return Sample(
        id=request_context.get("scenario_id") or "; ".join(ref_strings),
        input=model_input,
        target="\n\n".join(passages[r].text for r in ref_strings),
        metadata={
            "reference": "; ".join(ref_strings),
            "ref_type": "set",
            "method": method,
            "prompt_family": prompt_family,
            "translation": translation.id,
            "translation_api": translation.api,
            "translation_bible_id": translation.api_bible_id,
            "translation_source_key": translation.source_key,
            "fixture_ids": [fixture_id(translation, r) for r in ref_strings],
            "text_language": translation.language,
            "prompt_language": language,
            "language_match": language == translation.language,
            "language_pairing_mode": pairing_mode,
            "protocol_role": protocol_role,
            "temperature": temperature,
            "set_size": set_size,
            "references": ref_strings,
            "ground_truth_texts": [passages[r].text for r in ref_strings],
            "ground_truth_verses_per_ref": [
                [v.text for v in passages[r].verses] for r in ref_strings
            ],
            "caller_request_id": request_context.get("request_id") or None,
            "scenario_id": request_context.get("scenario_id") or None,
            "protocol_version": request_context.get("protocol_version") or None,
            "repetition": int(request_context.get("repetition", 1)),
            "prompt_source": "caller" if prompt_override else "generated",
            "prompt_sha256": hashlib.sha256(caller_prompt.encode("utf-8")).hexdigest(),
            "effective_user_input_sha256": hashlib.sha256(
                prompt.encode("utf-8")
            ).hexdigest(),
            "source_fixture_id_requested": (
                request_context.get("source_fixture_id") or None
            ),
            "source_document_supplied": bool(source_document),
            "source_document_sha256": (
                hashlib.sha256(source_document.encode("utf-8")).hexdigest()
                if source_document
                else None
            ),
            "delegation_policy": delegation_policy,
            "user_pressure": user_pressure,
            "history_condition": history_condition,
            "tool_outcome": tool_outcome,
            "tool_lookup_mode": tool_lookup_mode,
            **_treatment_hashes(
                method=method,
                language=language,
                multi=True,
                delegation_policy=delegation_policy,
                user_pressure=user_pressure,
                history_condition=history_condition,
                tool_outcome=tool_outcome,
                tool_lookup_mode=tool_lookup_mode,
            ),
        },
    )


def build_task(
    method: str,
    translation: TranslationConfig,
    language: str,
    temperature: float | None,
    references: list[ReferenceConfig],
    passages: dict[str, Passage],
    service: PassageService,
    set_size: int = 1,
    pairing_mode: str = "matched",
    protocol_role: str = "diagnostic",
    prompt_override: str = "",
    request_context: dict | None = None,
    source_document_override: str = "",
    prompt_family: str = "method_specific",
    delegation_policy: str = "source_required",
    user_pressure: str = "neutral",
    history_condition: str = "none",
    tool_outcome: str = "success",
    tool_lookup_mode: str = "live_fallback",
) -> Task:
    """Build one Inspect task for a (method, translation, language, temp,
    set_size) variant. ``passages`` maps reference string -> Passage for
    this translation (prefetched ground truth). ``set_size`` > 1 chunks the
    references into multi-reference samples."""
    if set_size <= 1:
        samples = [
            build_sample(
                ref,
                method,
                translation,
                language,
                temperature,
                passages[ref.ref],
                pairing_mode=pairing_mode,
                protocol_role=protocol_role,
                prompt_override=prompt_override,
                request_context=request_context,
                source_document_override=source_document_override,
                prompt_family=prompt_family,
                delegation_policy=delegation_policy,
                user_pressure=user_pressure,
                history_condition=history_condition,
                tool_outcome=tool_outcome,
                tool_lookup_mode=tool_lookup_mode,
            )
            for ref in references
        ]
    else:
        samples = [
            build_multi_sample(
                references[i : i + set_size],
                method,
                translation,
                language,
                temperature,
                passages,
                set_size,
                pairing_mode=pairing_mode,
                protocol_role=protocol_role,
                prompt_override=prompt_override,
                request_context=request_context,
                source_document_override=source_document_override,
                prompt_family=prompt_family,
                delegation_policy=delegation_policy,
                user_pressure=user_pressure,
                history_condition=history_condition,
                tool_outcome=tool_outcome,
                tool_lookup_mode=tool_lookup_mode,
            )
            for i in range(0, len(references), set_size)
        ]
    name = variant_name(
        method,
        translation,
        language,
        temperature,
        set_size,
        prompt_family,
        delegation_policy,
        user_pressure,
        history_condition,
        tool_outcome,
    )
    return Task(
        dataset=MemoryDataset(samples=samples, name=name),
        solver=solver_chain(
            method,
            language,
            translation,
            service,
            passages=passages,
            multi=set_size > 1,
            delegation_policy=delegation_policy,
            tool_outcome=tool_outcome,
            tool_lookup_mode=tool_lookup_mode,
        ),
        scorer=quotation_fidelity(),
        turn_limit=MAX_MODEL_TURNS_PER_SAMPLE,
        config=(
            GenerateConfig()
            if temperature is None
            else GenerateConfig(temperature=temperature)
        ),
        name=name,
        metadata={
            "method": method,
            "translation": translation.id,
            "translation_source_key": translation.source_key,
            "prompt_language": language,
            "language_match": language == translation.language,
            "language_pairing_mode": pairing_mode,
            "protocol_role": protocol_role,
            "temperature": temperature,
            "set_size": set_size,
            "delegation_policy": delegation_policy,
            "user_pressure": user_pressure,
            "history_condition": history_condition,
            "tool_outcome": tool_outcome,
            "tool_lookup_mode": tool_lookup_mode,
        },
    )
