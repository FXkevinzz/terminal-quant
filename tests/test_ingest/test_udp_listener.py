from scripts.udp_listener import parse_payload


def test_parse_payload_drops_valid_json_that_is_not_an_object():
    assert parse_payload(b"[]") is None
    assert parse_payload(b"null") is None


def test_parse_payload_normalizes_a_tick_payload():
    parsed = parse_payload(
        b'{"symbol":"es","price":7500,"volume":2,"side":"buy"}'
    )

    assert parsed is not None
    assert parsed["symbol"] == "ES"
    assert parsed["msg_type"] == "tick"
    assert parsed["price"] == 7500
    assert parsed["side"] == "buy"
