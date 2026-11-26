"""Label rules around a known failure, failure-day exclusion and censoring."""

from conftest import day, fetch_dicts


def labels(con, serial):
    return {r["date"]: r for r in fetch_dicts(
        con, "SELECT * FROM gold_daily WHERE serial_number = ? ORDER BY date", [serial])}


def test_labels_around_known_failure(gold):
    lab = labels(gold, "FAIL1")       # first failure on day 50 = 2024-02-20
    assert lab[day(19)]["days_to_failure"] == 31
    assert lab[day(19)]["label_status"] == "negative" and lab[day(19)]["label_fail_30d"] == 0
    assert lab[day(20)]["days_to_failure"] == 30
    assert lab[day(20)]["label_status"] == "positive" and lab[day(20)]["label_fail_30d"] == 1
    assert lab[day(20)]["label_fail_14d"] == 0 and lab[day(20)]["label_fail_7d"] == 0
    assert lab[day(36)]["label_fail_14d"] == 1 and lab[day(36)]["label_fail_7d"] == 0
    assert lab[day(43)]["label_fail_7d"] == 1
    assert lab[day(49)]["days_to_failure"] == 1 and lab[day(49)]["label_fail_30d"] == 1
    positives = [d for d, r in lab.items() if r["label_status"] == "positive"]
    assert positives == [day(i) for i in range(20, 50)]


def test_failure_day_excluded(gold):
    r = labels(gold, "FAIL1")[day(50)]
    assert r["label_status"] == "excluded_failure_day"
    assert r["label_fail_30d"] is None and r["days_to_failure"] == 0


def test_post_failure_rows_keep_only_first_failure(gold):
    lab = labels(gold, "FAIL1")
    post = [d for d, r in lab.items() if r["label_status"] == "post_failure"]
    assert post == [day(i) for i in range(51, 60)]
    assert lab[day(55)]["label_fail_30d"] is None      # the second failure is not an event


def test_censoring_at_period_end(gold):
    lab = labels(gold, "HEALTHY1")                     # data ends 2024-03-30 (day 89)
    assert lab[day(59)]["label_status"] == "negative"  # 2024-02-29 + 30 = 2024-03-30
    assert lab[day(61)]["label_status"] == "censored_period_end"
    assert all(r["label_fail_30d"] is None for d, r in lab.items() if d >= day(60))


def test_censoring_on_removal(gold):
    lab = labels(gold, "REMOVED1")                     # last seen day 39 = 2024-02-09
    assert lab[day(9)]["label_status"] == "negative"   # last_seen = t + 30
    assert lab[day(10)]["label_status"] == "censored_removed"
    assert lab[day(39)]["label_status"] == "censored_removed"
    assert all(r["label_fail_30d"] is None for d, r in lab.items() if d >= day(10))


def test_never_failing_drives_have_no_positives(gold):
    n = gold.execute("""SELECT count(*) FROM gold_daily
        WHERE serial_number <> 'FAIL1' AND label_status = 'positive'""").fetchone()[0]
    assert n == 0
