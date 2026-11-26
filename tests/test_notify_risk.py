from velib_alert.notify import risk_notification_text


def test_resume_des_stations_a_risque() -> None:
    text = risk_notification_text([("A", 0.61), ("B", 0.45), ("C", 0.4), ("D", 0.31)])
    assert text == "🤖 4 station(s) à risque d'être presque vide dans 30 min : A (61%), B (45%), C (40%) (+1)"


def test_rien_a_signaler() -> None:
    assert risk_notification_text([]) is None
