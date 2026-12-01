from training.naming import slide_id


def test_slide_id_handles_polarization_suffix():
    assert slide_id("001(+)") == "001"
    assert slide_id("001(-)") == "001"


def test_slide_id_handles_numeric_series():
    assert slide_id("1-13-1-2") == "1-13"
    assert slide_id("2-4-3-2") == "2-4"
    assert slide_id("2") == "2"


def test_slide_id_handles_chinese_names():
    assert slide_id("变3堇青石角岩2-2") == "变3堇青石角岩"
    assert slide_id("沉8长石石英砂岩1-7") == "沉8长石石英砂岩"
