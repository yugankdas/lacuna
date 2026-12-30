"""Read-only iCalendar normalization and overlap detection implementation."""
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


_WORKSPACE_ROOT = Path("/work/data")
_DATE_PATTERN = re.compile(r"\d{8}\Z")
_OFFSET_PATTERN = re.compile(r"([+-])(\d{2}):?(\d{2})\Z")
_DURATION_PATTERN = re.compile(
    r"P(?:(?P<weeks>\d+)W|(?:(?P<days>\d+)D)?"
    r"(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?"
    r"(?:(?P<seconds>\d+)S)?)?)\Z"
)


def _split_quoted(value, separator):
    parts = []
    current = []
    quoted = False
    escaped = False
    for character in value:
        if character == separator and not quoted:
            parts.append("".join(current))
            current = []
            continue
        current.append(character)
        if character == '"' and not escaped:
            quoted = not quoted
        if character == "\\" and not escaped:
            escaped = True
        else:
            escaped = False
    parts.append("".join(current))
    return parts


def _parse_content_line(line):
    if ":" not in line:
        return None
    left, value = line.split(":", 1)
    segments = _split_quoted(left, ";")
    name = segments[0].rsplit(".", 1)[-1].upper()
    parameters = {}
    for segment in segments[1:]:
        if "=" not in segment:
            continue
        key, parameter_value = segment.split("=", 1)
        parameter_value = parameter_value.strip()
        if (
            len(parameter_value) >= 2
            and parameter_value.startswith('"')
            and parameter_value.endswith('"')
        ):
            parameter_value = parameter_value[1:-1]
        parameters[key.upper()] = parameter_value
    return name, parameters, value


def _unfold_lines(content):
    unfolded = []
    for line in content.splitlines():
        if line.startswith((" ", "\t")) and unfolded:
            unfolded[-1] += line[1:]
        else:
            unfolded.append(line)
    return unfolded


def _unescape_text(value):
    result = []
    index = 0
    escapes = {"n": "\n", "N": "\n", ",": ",", ";": ";", "\\": "\\"}
    while index < len(value):
        if value[index] == "\\" and index + 1 < len(value):
            next_character = value[index + 1]
            result.append(escapes.get(next_character, next_character))
            index += 2
        else:
            result.append(value[index])
            index += 1
    return "".join(result)


def _timezone_for(name):
    if not name or name.upper() in {"UTC", "GMT", "Z"}:
        return timezone.utc, "UTC"
    offset = _OFFSET_PATTERN.fullmatch(name)
    if offset is not None:
        hours = int(offset.group(2))
        minutes = int(offset.group(3))
        if hours > 23 or minutes > 59:
            raise ValueError(f"Unknown timezone: {name}")
        delta = timedelta(hours=hours, minutes=minutes)
        if offset.group(1) == "-":
            delta = -delta
        return timezone(delta), name
    try:
        return ZoneInfo(name), name
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone: {name}") from exc


def _as_utc(value):
    return value.astimezone(timezone.utc)


def _parse_datetime(value, parameters, calendar_timezone):
    value_type = parameters.get("VALUE", "").upper()
    timezone_name = (
        parameters.get("TZID")
        or calendar_timezone
        or "UTC"
    )
    if value_type == "DATE" or _DATE_PATTERN.fullmatch(value):
        if not _DATE_PATTERN.fullmatch(value):
            raise ValueError("Invalid date value.")
        local_date = datetime.strptime(value, "%Y%m%d").date()
        zone, resolved_name = _timezone_for(timezone_name)
        local_datetime = datetime.combine(local_date, time.min, tzinfo=zone)
        return _as_utc(local_datetime), True, resolved_name

    if value.endswith("Z"):
        formats = ("%Y%m%dT%H%M%SZ",)
        resolved_name = "UTC"
        zone = timezone.utc
        parse_value = value
    else:
        offset_datetime = re.fullmatch(
            r"(\d{8}T\d{4}(?:\d{2})?)([+-]\d{4})",
            value,
        )
        if offset_datetime is not None:
            parse_value = "".join(offset_datetime.groups())
            formats = ("%Y%m%dT%H%M%S%z", "%Y%m%dT%H%M%z")
            zone = None
            resolved_name = offset_datetime.group(2)
        else:
            formats = ("%Y%m%dT%H%M%S", "%Y%m%dT%H%M")
            zone, resolved_name = _timezone_for(timezone_name)
            parse_value = value

    parsed = None
    for date_format in formats:
        try:
            parsed = datetime.strptime(parse_value, date_format)
            break
        except ValueError:
            continue
    if parsed is None:
        raise ValueError("Invalid date-time value.")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=zone)
    return _as_utc(parsed), False, resolved_name


def _parse_duration(value):
    match = _DURATION_PATTERN.fullmatch(value)
    if match is None or not any(match.groupdict().values()):
        raise ValueError("Invalid duration value.")
    parts = {key: int(amount or 0) for key, amount in match.groupdict().items()}
    return timedelta(
        weeks=parts["weeks"],
        days=parts["days"],
        hours=parts["hours"],
        minutes=parts["minutes"],
        seconds=parts["seconds"],
    )


def _iso_utc(value):
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00",
        "Z",
    )


def _safe_input_path(ics_path):
    if not isinstance(ics_path, str) or not ics_path.strip():
        raise ValueError("ics_path must be a non-empty relative path.")
    root = _WORKSPACE_ROOT.resolve()
    path = (root / ics_path).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError("ics_path must remain inside the workspace.") from exc
    if not path.is_file():
        raise FileNotFoundError(f"iCalendar file not found: {ics_path}")
    return path


def _parse_calendar(content):
    calendar_timezone = None
    current = None
    events = []
    in_timezone_component = False

    for line in _unfold_lines(content):
        upper_line = line.upper()
        if current is None:
            if upper_line == "BEGIN:VTIMEZONE":
                in_timezone_component = True
                continue
            if upper_line == "END:VTIMEZONE":
                in_timezone_component = False
                continue
            if in_timezone_component:
                continue
            if upper_line == "BEGIN:VEVENT":
                current = {}
                continue
            parsed = _parse_content_line(line)
            if parsed is not None and parsed[0] == "X-WR-TIMEZONE":
                calendar_timezone = parsed[2].strip()
            continue

        if upper_line == "BEGIN:VEVENT":
            raise ValueError("Nested VEVENT components are invalid.")
        if upper_line == "END:VEVENT":
            events.append(current)
            current = None
            continue
        parsed = _parse_content_line(line)
        if parsed is None:
            current.setdefault("_issues", []).append("malformed_content_line")
            continue
        name, parameters, value = parsed
        if name in current:
            current.setdefault("_issues", []).append(
                f"duplicate_{name.lower()}"
            )
            continue
        current[name] = (parameters, value)

    if current is not None:
        raise ValueError("Unterminated VEVENT component.")

    normalized_events = []
    intervals = []
    for index, properties in enumerate(events, start=1):
        issues = list(properties.get("_issues", []))
        uid = properties.get("UID")
        if uid is None or not uid[1].strip():
            event_id = f"event-{index:04d}"
            issues.append("missing_uid")
        else:
            event_id = uid[1].strip()

        summary_property = properties.get("SUMMARY")
        if summary_property is None or not summary_property[1].strip():
            summary = None
            issues.append("missing_summary")
        else:
            summary = _unescape_text(summary_property[1])

        start_property = properties.get("DTSTART")
        end_property = properties.get("DTEND")
        duration_property = properties.get("DURATION")
        start_datetime = None
        end_datetime = None
        timezone_name = calendar_timezone or "UTC"
        start_is_date = False

        if start_property is None:
            issues.append("missing_start")
        else:
            parameters, value = start_property
            start_is_date = (
                parameters.get("VALUE", "").upper() == "DATE"
                or _DATE_PATTERN.fullmatch(value) is not None
            )
            timezone_name = parameters.get("TZID") or timezone_name
            try:
                start_datetime, start_is_date, timezone_name = _parse_datetime(
                    value,
                    parameters,
                    calendar_timezone,
                )
            except ValueError as exc:
                issue = (
                    "unknown_start_timezone"
                    if str(exc).startswith("Unknown timezone:")
                    else "invalid_start"
                )
                issues.append(issue)

        if end_property is not None:
            parameters, value = end_property
            if parameters.get("TZID"):
                timezone_name = timezone_name or parameters["TZID"]
            try:
                end_datetime, end_is_date, end_timezone = _parse_datetime(
                    value,
                    parameters,
                    calendar_timezone,
                )
                if not timezone_name:
                    timezone_name = end_timezone
                if start_property is not None and start_is_date != end_is_date:
                    issues.append("mismatched_date_time_types")
                    end_datetime = None
            except ValueError as exc:
                issues.append(
                    "unknown_end_timezone"
                    if str(exc).startswith("Unknown timezone:")
                    else "invalid_end"
                )
        elif duration_property is not None:
            try:
                duration = _parse_duration(duration_property[1])
            except ValueError:
                issues.append("invalid_duration")
            else:
                if start_datetime is None:
                    issues.append("duration_without_valid_start")
                else:
                    end_datetime = start_datetime + duration
        else:
            issues.append("missing_end")

        interval_valid = (
            start_datetime is not None
            and end_datetime is not None
            and "mismatched_date_time_types" not in issues
        )
        if interval_valid and end_datetime <= start_datetime:
            issues.append(
                "zero_length_interval"
                if end_datetime == start_datetime
                else "end_before_start"
            )
            interval_valid = False

        event = {
            "id": event_id,
            "summary": summary,
            "start": _iso_utc(start_datetime) if start_datetime else None,
            "end": _iso_utc(end_datetime) if end_datetime else None,
            "all_day": start_is_date,
            "timezone": timezone_name or "UTC",
            "issues": list(dict.fromkeys(issues)),
        }
        normalized_events.append(event)
        if interval_valid:
            intervals.append((event_id, start_datetime, end_datetime))

    conflicts = []
    for first_index, (first_id, first_start, first_end) in enumerate(intervals):
        for second_id, second_start, second_end in intervals[first_index + 1:]:
            overlap_start = max(first_start, second_start)
            overlap_end = min(first_end, second_end)
            if overlap_end > overlap_start:
                conflicts.append({
                    "event1_id": first_id,
                    "event2_id": second_id,
                    "overlap_seconds": int(
                        (overlap_end - overlap_start).total_seconds()
                    ),
                })
    return {"events": normalized_events, "conflicts": conflicts}


def run(*, ics_path):
    """Read, normalize, and compare calendar events without modifying the source."""
    path = _safe_input_path(ics_path)
    content = path.read_text(encoding="utf-8")
    return _parse_calendar(content)
