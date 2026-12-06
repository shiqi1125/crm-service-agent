from crm_agent.reflection import is_retryable, validate_args

SCHEMA = {"properties": {"order_id": {}, "amount_cents": {}, "reason": {}, "session_id": {}, "confirmed": {}},
          "required": ["order_id", "amount_cents", "reason", "session_id"]}


def test_argument_errors_are_retryable():
    assert is_retryable("order 5001 not found")
    assert is_retryable("missing required argument reason")


def test_state_errors_are_not_retryable():
    assert not is_retryable("only pending orders can be cancelled")
    assert not is_retryable("order o_5003 is shipped and cannot be changed")
    assert not is_retryable("refund amount exceeds what is left on the order")


def test_corrected_args_must_match_schema():
    assert validate_args({"order_id": "o_5001", "amount_cents": 1250, "reason": "damaged"}, SCHEMA)
    assert validate_args({"order_id": "o_5001"}, SCHEMA) is None                 # missing required
    assert validate_args({"order_id": "o_5001", "amount_cents": 1, "reason": "x", "coupon": "y"}, SCHEMA) is None
    assert validate_args("o_5001", SCHEMA) is None
