import pytest

from agent_harness.invention.calendar_tool_v2 import (
    _parse_calendar,
    _safe_input_path,
)


_FIXTURE = """BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//Lacuna Test//iCalendar Fixture//EN
BEGIN:VEVENT
UID:evt-1@lacuna.test
SUMMARY:Architecture Sync (NY)
DTSTART;TZID=America/New_York:20260510T090000
DTEND;TZID=America/New_York:20260510T103000
END:VEVENT
BEGIN:VEVENT
UID:evt-2@lacuna.test
SUMMARY:Afternoon Review
DTSTART:20260510T140000Z
DTEND:20260510T150000Z
END:VEVENT
BEGIN:VEVENT
UID:evt-3@lacuna.test
SUMMARY:Cross-Midnight Deploy
DTSTART:20260510T230000Z
DTEND:20260511T013000Z
END:VEVENT
BEGIN:VEVENT
UID:evt-4@lacuna.test
SUMMARY:Company Holiday
DTSTART;VALUE=DATE:20260510
DTEND;VALUE=DATE:20260511
END:VEVENT
BEGIN:VEVENT
SUMMARY:Event Missing UID
DTSTART:20260512T100000Z
DTEND:20260512T110000Z
END:VEVENT
BEGIN:VEVENT
UID:evt-6@lacuna.test
SUMMARY:Malformed Timestamp Event
DTSTART:not-a-valid-date
DTEND:20260512T120000Z
END:VEVENT
END:VCALENDAR
"""


def test_normalizes_timezone_all_day_and_malformed_events():
    result = _parse_calendar(_FIXTURE)
    events = result["events"]

    assert events[0]["start"] == "2026-05-10T13:00:00Z"
    assert events[0]["end"] == "2026-05-10T14:30:00Z"
    assert events[0]["timezone"] == "America/New_York"
    assert events[3]["all_day"] is True
    assert events[3]["start"] == "2026-05-10T00:00:00Z"
    assert events[3]["end"] == "2026-05-11T00:00:00Z"
    assert events[4]["id"] == "event-0005"
    assert events[4]["issues"] == ["missing_uid"]
    assert events[5]["start"] is None
    assert events[5]["issues"] == ["invalid_start"]

    conflicts = {
        (item["event1_id"], item["event2_id"]): item["overlap_seconds"]
        for item in result["conflicts"]
    }
    assert conflicts == {
        ("evt-1@lacuna.test", "evt-2@lacuna.test"): 1800,
        ("evt-1@lacuna.test", "evt-4@lacuna.test"): 5400,
        ("evt-2@lacuna.test", "evt-4@lacuna.test"): 3600,
        ("evt-3@lacuna.test", "evt-4@lacuna.test"): 3600,
    }


def test_applies_calendar_timezone_to_floating_date_times():
    content = """BEGIN:VCALENDAR
X-WR-TIMEZONE:America/Los_Angeles
BEGIN:VEVENT
UID:floating
DTSTART:20260510T090000
DTEND:20260510T100000
END:VEVENT
END:VCALENDAR
"""

    event = _parse_calendar(content)["events"][0]

    assert event["start"] == "2026-05-10T16:00:00Z"
    assert event["end"] == "2026-05-10T17:00:00Z"
    assert event["timezone"] == "America/Los_Angeles"


def test_unfolds_and_unescapes_summary():
    content = """BEGIN:VCALENDAR
BEGIN:VEVENT
UID:folded
SUMMARY:Quarterly planning\\, pro
 duct review
DTSTART:20260510T090000Z
DTEND:20260510T100000Z
END:VEVENT
END:VCALENDAR
"""

    event = _parse_calendar(content)["events"][0]

    assert event["summary"] == "Quarterly planning, product review"


def test_unknown_timezone_is_preserved_as_an_event_issue():
    content = """BEGIN:VCALENDAR
BEGIN:VEVENT
UID:unknown-zone
DTSTART;TZID=Unknown/Timezone:20260510T090000
DTEND:20260510T100000Z
END:VEVENT
END:VCALENDAR
"""

    event = _parse_calendar(content)["events"][0]

    assert event["start"] is None
    assert event["timezone"] == "Unknown/Timezone"
    assert event["issues"] == ["missing_summary", "unknown_start_timezone"]


def test_rejects_paths_that_escape_the_workspace():
    with pytest.raises(ValueError, match="inside the workspace"):
        _safe_input_path("../data-sibling/secret.ics")
