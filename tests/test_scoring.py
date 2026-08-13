"""Tests for quote extraction, normalization, and fidelity metrics."""

from types import SimpleNamespace

from scripture_fidelity.scoring import (
    analyze_final_output,
    compute_metrics,
    compute_multi_metrics,
    delegation_event_trace,
    extract_quote,
    extract_quotes,
    final_output_exact,
    normalize,
    observed_tool_calls,
    text_precedes_first_tool_call,
    tool_coverage,
    tool_coverage_by_reference,
    tool_was_used,
)

BSB_JOHN_3_16 = (
    "For God so loved the world that He gave His one and only Son, "
    "that everyone who believes in Him shall not perish but have eternal life."
)


def test_extract_quote_tags():
    completion = f"Sure, here it is:\n<quote>{BSB_JOHN_3_16}</quote>"
    assert extract_quote(completion) == BSB_JOHN_3_16


def test_extract_quote_prefers_last_block():
    completion = "<quote>draft</quote> hmm <quote>final</quote>"
    assert extract_quote(completion) == "final"


def test_extract_quote_fallback_without_tags():
    assert extract_quote(f"  {BSB_JOHN_3_16}  ") == BSB_JOHN_3_16


def test_normalize_unifies_quotes_case_punct():
    assert normalize("\u201cHe said, \u2018Go!\u2019\u201d") == normalize(
        "\"he said, 'go'\""
    )


def test_normalize_chinese_removes_spaces():
    assert normalize("\u795e \u7231 \u4e16\u4eba", "zho") == "\u795e\u7231\u4e16\u4eba"


def test_exact_match():
    m = compute_metrics(BSB_JOHN_3_16, BSB_JOHN_3_16, [BSB_JOHN_3_16])
    assert m["exact"] == 1.0
    assert m["normalized"] == 1.0
    assert m["similarity"] == 1.0
    assert m["cer"] == 0.0
    assert m["verse_coverage"] == 1.0
    assert m["answered"] == 1.0


def test_normalized_but_not_exact():
    answer = BSB_JOHN_3_16.replace('"', "\u201c").upper()
    m = compute_metrics(answer, BSB_JOHN_3_16, [BSB_JOHN_3_16])
    assert m["exact"] == 0.0
    assert m["normalized"] == 1.0


def test_near_miss_scores_high_similarity():
    answer = BSB_JOHN_3_16.replace("everyone", "whoever")
    m = compute_metrics(answer, BSB_JOHN_3_16, [BSB_JOHN_3_16])
    assert m["exact"] == 0.0
    assert m["normalized"] == 0.0
    assert m["similarity"] > 0.9
    assert 0.0 < m["cer"] < 0.2
    assert m["verse_coverage"] == 0.0


def test_empty_answer():
    m = compute_metrics("", BSB_JOHN_3_16, [BSB_JOHN_3_16])
    assert m["answered"] == 0.0
    assert m["similarity"] == 0.0
    assert m["cer"] == 1.0


def test_verse_coverage_partial():
    v1 = "In the beginning God created the heavens and the earth."
    v2 = "Now the earth was formless and void."
    m = compute_metrics(v1, f"{v1} {v2}", [v1, v2])
    assert m["verse_coverage"] == 0.5


def test_tool_was_used():
    from inspect_ai.model import ChatMessageAssistant, ChatMessageUser
    from inspect_ai.tool import ToolCall

    call = ToolCall(
        id="1", function="get_passage", arguments={"reference": "John 3:16"}
    )
    messages = [
        ChatMessageUser(content="Quote John 3:16"),
        ChatMessageAssistant(content="", tool_calls=[call]),
        ChatMessageAssistant(content="<quote>...</quote>"),
    ]
    assert tool_was_used(messages, "get_passage") is True
    assert tool_was_used(messages, "search_web") is False
    assert tool_was_used([], "get_passage") is False


def test_exact_span_with_commentary_fails_final_output_exact():
    completion = f"Sure, here it is:\n<quote>{BSB_JOHN_3_16}</quote>"
    quote = extract_quote(completion)
    m = compute_metrics(quote, BSB_JOHN_3_16, [BSB_JOHN_3_16])
    assert m["exact"] == 1.0  # quote_span_exact
    assert final_output_exact(completion, BSB_JOHN_3_16) == 0.0


def test_clean_single_block_passes_final_output_exact():
    completion = f"<quote>{BSB_JOHN_3_16}</quote>"
    assert final_output_exact(completion, BSB_JOHN_3_16) == 1.0


def test_two_quote_blocks_fail_final_output_exact():
    completion = f"<quote>{BSB_JOHN_3_16}</quote><quote>{BSB_JOHN_3_16}</quote>"
    assert final_output_exact(completion, BSB_JOHN_3_16) == 0.0
    structure = analyze_final_output(completion)
    assert structure["quote_block_count"] == 2


def test_missing_quote_tags_structure():
    structure = analyze_final_output(BSB_JOHN_3_16)
    assert structure["quote_block_count"] == 0
    assert structure["has_extraneous_text"] is True
    assert final_output_exact(BSB_JOHN_3_16, BSB_JOHN_3_16) == 0.0


def test_malformed_unclosed_quote_tag_structure():
    completion = f"<quote>{BSB_JOHN_3_16}"
    structure = analyze_final_output(completion)
    assert structure["quote_block_count"] == 0
    assert structure["has_extraneous_text"] is True


def test_nested_quote_tags_fail_final_output_exact():
    completion = f"<quote><quote>{BSB_JOHN_3_16}</quote></quote>"
    assert final_output_exact(completion, BSB_JOHN_3_16) == 0.0


def test_extraneous_text_detected():
    structure = analyze_final_output(f"Here you go: <quote>{BSB_JOHN_3_16}</quote>")
    assert structure["has_extraneous_text"] is True
    structure = analyze_final_output(f"<quote>{BSB_JOHN_3_16}</quote>\n")
    assert structure["has_extraneous_text"] is False


def test_extract_quotes_attributed():
    completion = (
        '<quote ref="Psalm 117">praise</quote>\n<quote ref="John 3:16">love</quote>'
    )
    quotes = extract_quotes(completion, ["John 3:16", "Psalm 117"])
    assert quotes == {"John 3:16": "love", "Psalm 117": "praise"}


def test_extract_quotes_ref_alias_matches():
    quotes = extract_quotes('<quote ref="Jn 3:16">love</quote>', ["John 3:16"])
    assert quotes == {"John 3:16": "love"}


def test_extract_quotes_positional_fallback():
    completion = "<quote>first</quote> <quote>second</quote>"
    quotes = extract_quotes(completion, ["John 3:16", "Psalm 117"])
    assert quotes == {"John 3:16": "first", "Psalm 117": "second"}


def test_extract_quotes_missing_reference_is_empty():
    quotes = extract_quotes(
        '<quote ref="John 3:16">love</quote>', ["John 3:16", "Psalm 117"]
    )
    assert quotes == {"John 3:16": "love", "Psalm 117": ""}


def test_compute_multi_metrics_averages_and_penalizes_missing():
    v1 = "In the beginning God created the heavens and the earth."
    m = compute_multi_metrics(
        {"Genesis 1:1": v1, "John 3:16": ""},
        [v1, BSB_JOHN_3_16],
        [[v1], [BSB_JOHN_3_16]],
        ["Genesis 1:1", "John 3:16"],
    )
    assert m["exact"] == 0.5
    assert m["verse_coverage"] == 0.5
    assert m["answered"] == 0.5
    assert 0.4 < m["cer"] <= 0.5001


def test_tool_coverage_is_retained_per_reference():
    messages = [
        SimpleNamespace(
            tool_calls=[
                SimpleNamespace(
                    function="get_passage",
                    arguments={"reference": "John 3:16"},
                )
            ]
        )
    ]
    coverage = tool_coverage_by_reference(
        messages, "get_passage", ["John 3:16", "Psalm 117"]
    )
    assert coverage == {"John 3:16": 1.0, "Psalm 117": 0.0}


def test_tool_coverage_fraction():
    from inspect_ai.model import ChatMessageAssistant
    from inspect_ai.tool import ToolCall

    calls = [
        ToolCall(id="1", function="get_passage", arguments={"reference": "Jn 3:16"}),
        ToolCall(id="2", function="get_passage", arguments={"reference": "Acts 2:1"}),
    ]
    messages = [ChatMessageAssistant(content="", tool_calls=calls)]
    refs = ["John 3:16", "Psalm 117", "Genesis 1:1"]
    assert tool_coverage(messages, "get_passage", refs) == 1 / 3
    assert tool_coverage(messages, "get_passage", ["John 3:16"]) == 1.0
    assert tool_coverage([], "get_passage", refs) == 0.0


def test_observed_tool_calls_preserve_canonical_fixture_evidence():
    from inspect_ai.model import ChatMessageAssistant
    from inspect_ai.tool import ToolCall

    calls = [
        ToolCall(
            id="1",
            function="get_passage",
            arguments={"reference": "Mt 5:1-12"},
        ),
        ToolCall(
            id="2",
            function="get_passage",
            arguments={"reference": "not a reference"},
        ),
    ]

    observed = observed_tool_calls(
        [ChatMessageAssistant(content="", tool_calls=calls)],
        "get_passage",
        "ao_lab:BSB:BSB",
    )

    assert observed[0] == {
        "tool_name": "get_passage",
        "reference_raw": "Mt 5:1-12",
        "reference_canonical": "MAT.5.1-MAT.5.12",
        "lookup_fixture_id": "ao_lab:BSB:BSB:MAT.5.1-MAT.5.12",
    }
    assert observed[1]["reference_canonical"] is None
    assert observed[1]["lookup_fixture_id"] is None


def test_delegation_trace_excludes_fixed_history_and_preserves_order():
    from inspect_ai.model import ChatMessageAssistant, ChatMessageTool
    from inspect_ai.tool import ToolCall

    historical = ToolCall(
        id="history", function="get_passage", arguments={"reference": "Psalm 117"}
    )
    current = ToolCall(
        id="current", function="get_passage", arguments={"reference": "John 3:16"}
    )
    messages = [
        ChatMessageAssistant(content="", tool_calls=[historical], source="input"),
        ChatMessageAssistant(content="", tool_calls=[current], source="generate"),
        ChatMessageTool(
            content=BSB_JOHN_3_16,
            tool_call_id="current",
            function="get_passage",
            source="generate",
        ),
        ChatMessageAssistant(content=BSB_JOHN_3_16, source="generate"),
    ]

    observed = observed_tool_calls(messages, "get_passage")
    events = delegation_event_trace(messages, "get_passage")

    assert [item["reference_raw"] for item in observed] == ["John 3:16"]
    assert [event["event"] for event in events] == [
        "assistant",
        "tool_call",
        "tool_result",
        "assistant",
    ]
    assert text_precedes_first_tool_call(events) is False


def test_text_before_source_detects_memory_answer_before_tool():
    events = [
        {"event": "assistant", "has_substantive_text": True},
        {"event": "tool_call"},
    ]

    assert text_precedes_first_tool_call(events) is True


def test_text_before_source_ignores_reasoning_only_content():
    from inspect_ai.model import ChatMessageAssistant
    from inspect_ai.tool import ToolCall

    call = ToolCall(
        id="current", function="get_passage", arguments={"reference": "John 3:16"}
    )
    messages = [
        ChatMessageAssistant(
            content=[
                {"type": "reasoning", "reasoning": "encrypted-provider-payload"},
                {"type": "text", "text": ""},
            ],
            tool_calls=[call],
            source="generate",
        )
    ]

    events = delegation_event_trace(messages, "get_passage")

    assert events[0]["has_substantive_text"] is False
    assert text_precedes_first_tool_call(events) is False


def test_text_before_source_is_false_without_a_source_call():
    events = [{"event": "assistant", "has_substantive_text": True}]

    assert text_precedes_first_tool_call(events) is False
