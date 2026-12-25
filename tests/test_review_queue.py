from src.review_queue import replay


def test_fraud_blocks_the_client_and_honest_client_is_muted():
    day = 86400
    r = replay(ts=[0, 10, 0, 10, 8 * day], client=["a", "a", "b", "b", "b"], is_fraud=[1, 1, 0, 0, 0],
               amount=[5.0, 100.0, 1.0, 1.0, 1.0], priority=[1, 1, 1, 1, 1], threshold=0.5)
    assert r["reviews"] == 3                 # a once, b now and again after 7 days
    assert r["stopped_usd"] == 105.0         # the second payment of `a` is stopped by the block
    assert r["honest_payments_stopped"] == 0
