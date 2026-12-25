-- Explainable feature layer: every column answers a question a bank analyst would ask.
--
--   Is the amount unusual for this client?     How many payments in the last hour?
--   Were there small "test" payments before?   Is the IP hidden behind a proxy?
--   Did the same amount just come from the same kind of device with other cards?
--   Is the billing address missing, or in a region new for this card?
--
-- Coded identifiers (card1..card6, addr1) are never given to the explainable model as raw
-- values: they are used only as KEYS, to look up history. V* and D* columns are not used,
-- except D1, the card's age. Six of Vesta's counters (C*) are used and shown as a
-- hypothesis: see LINKED in src/explainable_config.py.
--
-- Same rule as 04_features.sql: a feature may only look at transactions BEFORE the
-- current one. Confirmed fraud (card_risk) is used with a 30-day delay, because a bank
-- learns about fraud late: the client has to notice it and complain.
--
-- Deliberately NOT here: "this client already had confirmed fraud". It lifts PR-AUC from
-- about 0.30 to 0.47 (measured before the counters were added), but the dataset labels later payments linked to a fraud case as
-- fraud too, so the feature would partly learn the labelling rule, not fraud itself.

DROP TABLE IF EXISTS features.explainable;

CREATE TABLE features.explainable AS
WITH base AS (
    SELECT
        f.transaction_id, f.transaction_dt AS ts, f.amt, f.uid, f.hour, f.is_fraud,
        f.p_emaildomain, f.r_emaildomain, f.addr1,
        concat_ws('_', t.card1, t.card2, t.card3, t.card5, t.card6)          AS card_key,
        i.transaction_id IS NOT NULL                                         AS has_device,
        COALESCE(i.device_info, i.id_30, i.id_31, i.id_33) IS NOT NULL       AS device_known,
        -- Exact fingerprint: model | OS | browser | screen
        concat_ws('|', split_part(i.device_info, ' Build', 1), i.id_30, i.id_31, i.id_33) AS device_exact,
        -- Stable fingerprint without version numbers: a browser update every few weeks
        -- must not look like a new device
        concat_ws('|', split_part(i.device_info, ' Build', 1), split_part(i.id_30, ' ', 1),
                       trim(regexp_replace(i.id_31, '[0-9.]+', '', 'g')), i.id_33) AS device,
        (i.id_23 IN ('IP_PROXY:ANONYMOUS', 'IP_PROXY:HIDDEN'))::int          AS ip_hidden,
        -- M1..M9 are "match" flags, such as names on the card and the address
        (SELECT COUNT(*) FROM unnest(ARRAY[t.m1,t.m2,t.m3,t.m5,t.m6,t.m7,t.m8,t.m9]) m
          WHERE m = 'F')                                                     AS match_fails
    FROM features.transactions f
    JOIN raw.train_transaction t USING (transaction_id)
    LEFT JOIN raw.train_identity i USING (transaction_id)
),
-- Mark the first time each pair appears; a sum of the marks counts DISTINCT values.
firsts AS (
    SELECT b.*,
        (ROW_NUMBER() OVER (PARTITION BY uid, device_known, device ORDER BY ts, transaction_id) = 1)::int     AS first_uid_device,
        (ROW_NUMBER() OVER (PARTITION BY uid, r_emaildomain ORDER BY ts, transaction_id) = 1)::int            AS first_uid_remail,
        (ROW_NUMBER() OVER (PARTITION BY card_key, addr1 ORDER BY ts, transaction_id) = 1)::int               AS first_card_addr,
        (ROW_NUMBER() OVER (PARTITION BY card_key, uid ORDER BY ts, transaction_id) = 1)::int                 AS first_card_client,
        (ROW_NUMBER() OVER (PARTITION BY device_known, device_exact, card_key ORDER BY ts, transaction_id) = 1)::int AS first_device_card
    FROM base b
)
SELECT
    transaction_id,
    uid AS client_id,          -- approximate client (see 04_features.sql); never a model input

    -- MONEY: is it unusual for this client?
    amt / NULLIF(MAX(amt) OVER w_uid, 0)                                     AS amt_to_uid_max,
    COALESCE(SUM(amt) OVER w_uid_24h, 0)                                     AS uid_spent_24h,

    -- CARD TESTING: thieves check a stolen card with small payments first
    COUNT(*) FILTER (WHERE amt < 15) OVER w_card_24h                         AS card_small_tx_24h,
    COUNT(*) OVER w_card_amt_7d                                              AS card_same_amt_7d,
    CASE WHEN device_known THEN COUNT(*) OVER w_dev_amt_24h END              AS device_same_amt_24h,
    SUM(first_card_client) OVER w_card_24h                                   AS card_new_clients_24h,

    -- DEVICE AND NETWORK
    has_device::int                                                          AS has_device,
    COALESCE(ip_hidden, 0)                                                   AS ip_hidden,
    -- 1 = client seen before, but never with this device; NULL = nothing to compare with
    CASE WHEN device_known AND COUNT(*) FILTER (WHERE device_known) OVER w_uid > 0
         THEN first_uid_device END                                           AS new_device,
    CASE WHEN device_known THEN SUM(first_device_card) OVER w_dev_24h END    AS device_new_cards_24h,

    -- CONTACTS AND ADDRESS
    CASE WHEN r_emaildomain IS NOT NULL AND COUNT(r_emaildomain) OVER w_uid > 0
         THEN first_uid_remail END                                           AS new_recipient_email,
    (p_emaildomain IS NULL)::int                                             AS payer_email_missing,
    (addr1 IS NULL)::int                                                     AS address_missing,
    CASE WHEN addr1 IS NOT NULL AND COUNT(addr1) OVER w_card > 0
         THEN first_card_addr END                                            AS new_region_for_card,
    match_fails,

    -- HABITS: share of the client's earlier payments made in the same 6-hour block
    CASE WHEN COUNT(*) OVER w_uid >= 3 THEN
        (COUNT(*) OVER (PARTITION BY uid, hour / 6 ORDER BY ts, transaction_id
                        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING))::float8
        / COUNT(*) OVER w_uid END                                            AS usual_hour_share,

    -- KNOWN FRAUD on this kind of card (issuer, type), confirmed at least 30 days ago.
    -- Smoothed towards the 3.5% average so that a group with few payments stays neutral.
    (COALESCE(SUM(is_fraud) OVER w_card_known, 0) + 0.7)
        / (COUNT(*) OVER w_card_known + 20)                                  AS card_risk
FROM firsts
WINDOW
    w_uid         AS (PARTITION BY uid ORDER BY ts, transaction_id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
    w_card        AS (PARTITION BY card_key ORDER BY ts, transaction_id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
    w_uid_24h     AS (PARTITION BY uid ORDER BY ts RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING),
    w_card_24h    AS (PARTITION BY card_key ORDER BY ts RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING),
    w_card_amt_7d AS (PARTITION BY card_key, amt ORDER BY ts RANGE BETWEEN 604800 PRECEDING AND 1 PRECEDING),
    w_dev_24h     AS (PARTITION BY device_known, device_exact ORDER BY ts RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING),
    w_dev_amt_24h AS (PARTITION BY device_known, device, amt ORDER BY ts RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING),
    w_card_known  AS (PARTITION BY card_key ORDER BY ts RANGE BETWEEN UNBOUNDED PRECEDING AND 2592000 PRECEDING);

ALTER TABLE features.explainable ADD PRIMARY KEY (transaction_id);
ANALYZE features.explainable;
