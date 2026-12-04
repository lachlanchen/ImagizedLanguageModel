from scripts.etym.prepare_printed_derivative_heads import heading


def span(word, font="Helvetica-Bold", color=0, size=10, x=30, y=100):
    return {
        "text": word,
        "font": font,
        "color": color,
        "size": size,
        "bbox": (x, y, x + 18, y + size),
    }


def test_heading_uses_the_pictured_span_after_the_same_white_index():
    white = span("example", "Courier", 0xFFFFFF, 1.92, y=101)
    printed = span("example")
    result = heading([(0, 0, white), (1, 0, printed)], "example")
    assert result[:3] == (1, 0, printed)
    assert result[3]["line"] == 0 and result[3]["color"] == 0xFFFFFF
    assert heading([(0, 0, printed)], "example") == (0, 0, printed, None)


def test_unrelated_marks_never_authorize_later_headwords():
    printed = span("example")
    for before in [
        span("else", "Courier", 0xFFFFFF, 1.92),
        span("example", "Courier", 0, 1.92),
        span("example", "Courier", 0xFFFFFF, 1.92, x=31),
        span("example", "Courier", 0xFFFFFF, 1.92, y=114),
    ]:
        assert heading([(0, 0, before), (1, 0, printed)], "example") is None
    assert heading([(0, 0, span("Example"))], "example") is None
