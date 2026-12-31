"""Unit tests for the SQL filter builder used by the history endpoints."""
from backend.database import build_filters


def test_no_filters_gives_empty_where():
    assert build_filters() == ("", [])


def test_filters_are_joined_with_and_in_order():
    where, args = build_filters(predicted_class="Suspect", priority="High")
    assert where == "WHERE predicted_class = ? AND review_priority = ?"
    assert args == ["Suspect", "High"]


def test_search_matches_record_id_or_notes():
    where, args = build_filters(q="abc")
    search = "(record_id LIKE ? ESCAPE '\\' OR notes LIKE ? ESCAPE '\\')"
    assert where == f"WHERE {search}"
    assert args == ["%abc%", "%abc%"]

    # A matching note must not bypass the batch filter, or an ID the date filter.
    where, args = build_filters(batch_id="B1", q="abc", date_from="2026-12-01")
    assert where == f"WHERE batch_id = ? AND {search} AND created_at >= ?"
    assert args == ["B1", "%abc%", "%abc%", "2026-12-01"]


def test_bare_end_date_covers_the_whole_day():
    _, args = build_filters(date_to="2026-12-18")
    assert args == ["2026-12-18T24:00:00"]


def test_end_timestamp_is_kept_as_given():
    _, args = build_filters(date_to="2026-12-18T10:00:00")
    assert args == ["2026-12-18T10:00:00"]


def test_flagged_adds_condition_without_parameters():
    where, args = build_filters(flagged=True)
    assert where == "WHERE predicted_class != 'Normal'"
    assert args == []


def test_flagged_false_does_not_filter():
    assert build_filters(flagged=False) == ("", [])
