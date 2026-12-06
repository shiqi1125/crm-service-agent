from crm_agent.tool_schemas import REWRITES, apply

SPECS = [{"type": "function", "function": {
    "name": "issue_refund", "description": "Refund part or all of an order.",
    "parameters": {"properties": {"amount_cents": {"type": "integer"}, "reason": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "unknown_tool", "description": "x", "parameters": {}}}]


def test_rewrite_spells_out_units():
    out = apply(SPECS, "rewritten")
    fn = out[0]["function"]
    assert "CENTS" in fn["parameters"]["properties"]["amount_cents"]["description"]
    assert fn["description"] == REWRITES["issue_refund"]["description"]
    assert out[1] == SPECS[1]


def test_original_variant_is_untouched_and_input_not_mutated():
    assert apply(SPECS, "original") is SPECS
    apply(SPECS, "rewritten")
    assert "description" not in SPECS[0]["function"]["parameters"]["properties"]["amount_cents"]
