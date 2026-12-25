"""The explainable model: which features it uses and how they are grouped into reasons.

Import-light on purpose: the API uses this file too.
"""
EXPLAINABLE_CATEGORICAL = ["product_cd", "card6", "device_type", "p_emaildomain", "r_emaildomain"]

# Reason group -> features. The API adds up the contributions of one group, so a person
# reads "unusual amount", not five separate numbers about the same thing.
REASON_GROUPS = {
    "amount": ["amt", "amt_to_uid_mean", "amt_to_uid_max", "uid_prev_mean_amt", "amt_cents", "uid_spent_24h"],
    "speed": ["uid_tx_last_1h", "uid_tx_last_24h", "secs_since_prev_tx"],
    "testing": ["card_small_tx_24h", "card_same_amt_7d", "device_same_amt_24h",
                "card_new_clients_24h", "device_new_cards_24h", "repeat_volume"],
    "history": ["uid_prev_tx", "d1"],
    "time": ["hour", "usual_hour_share"],
    "device": ["has_device", "device_type", "ip_hidden", "new_device"],
    "email": ["p_emaildomain", "r_emaildomain", "email_mismatch", "new_recipient_email", "payer_email_missing"],
    "address": ["address_missing", "new_region_for_card", "match_fails", "dist1"],
    "card": ["card6", "card_risk"],
    "product": ["product_cd"],
    "linked": ["c1", "c2", "c6", "c11"],
    "card_past": ["c13", "c14"],
}
EXPLAINABLE_FEATURES = [f for group in REASON_GROUPS.values() for f in group]

# Repeats are suspicious up to a point. In the train months 3-5 equal payments from one kind
# of device mean ~12% fraud, but 50+ mean ~0.4%: that is a bulk buyer (gift cards, top-ups),
# not a thief. So counters are capped at 10, and `repeat_volume` (starts to count above the cap,
# unconstrained) lets the model recognise bulk buyers.
COUNT_CAP = 10
CAPPED = ["uid_tx_last_1h", "uid_tx_last_24h", "card_small_tx_24h", "card_same_amt_7d",
          "device_same_amt_24h", "device_new_cards_24h", "card_new_clients_24h"]
REPEAT_SOURCES = ["uid_tx_last_24h", "card_same_amt_7d", "device_same_amt_24h"]

# Vesta's counters. The provider documents C1-C14 only as "counting, such as how many addresses
# are associated with the payment card"; the exact meaning of each column is hidden. Our reading
# is a hypothesis checked on the train months, and the demo says so:
#   c1, c2, c6, c11  how many different details are linked to the card: usually 1, rarely change,
#                    fraud 2.4% -> 13-18% when they are 10-50
#   c13, c14         the card's past: c13 usually grows by 1 per payment; at 0 fraud is ~14%.
#                    Weak spot: it is 0 for ~16% of clients with 3-5 earlier payments
# c5 and c9 are left out: they are ~0 for online payments and we have no reading for them.
# Capped at 50: above that the clients are mostly bulk buyers again.
LINKED_CAP = 50
LINKED = ["c1", "c2", "c6", "c11"]

# Common-sense constraints: raising these values (up to the cap) can never LOWER the risk.
# Without them a tree model may learn local noise ("4 payments an hour are safer than 3"),
# which no fraud analyst would accept.
NEVER_LOWERS_RISK = {
    "amt_to_uid_mean", "amt_to_uid_max", "uid_spent_24h", "uid_tx_last_1h", "uid_tx_last_24h",
    "card_small_tx_24h", "card_same_amt_7d", "device_same_amt_24h", "device_new_cards_24h",
    "ip_hidden", "card_risk", "address_missing", *LINKED,
}
# ... and a longer pause since the previous payment can never RAISE it
NEVER_RAISES_RISK = {"secs_since_prev_tx"}
