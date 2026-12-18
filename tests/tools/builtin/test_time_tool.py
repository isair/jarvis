"""Tests for the getTime tool."""

from datetime import datetime, timezone
from unittest.mock import Mock, patch

import pytest
import requests

from jarvis.tools.base import ToolContext
from jarvis.tools.builtin.time_tool import TimeTool
from jarvis.tools.registry import BUILTIN_TOOLS
from jarvis.tools.types import ToolExecutionResult
from jarvis.utils.time_context import format_time_context

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_network")]


class TestTimeTool:
    """Test the getTime tool behaviour."""

    def setup_method(self):
        self.tool = TimeTool()
        self.context = Mock(spec=ToolContext)
        self.context.user_print = Mock()
        self.context.cfg = Mock()
        self.context.cfg.location_enabled = True
        self.context.cfg.llm_tools_timeout_sec = 8.0
        self.context.redacted_text = ""

    def test_tool_properties(self):
        """Tool metadata: camelCase name, time-focused description, optional location."""
        assert self.tool.name == "getTime"
        assert "time" in self.tool.description.lower()
        assert self.tool.inputSchema["type"] == "object"
        assert "location" in self.tool.inputSchema["properties"]
        assert self.tool.inputSchema["required"] == []

    def test_registered_in_builtin_tools(self):
        """The router and reply loop must be able to select getTime."""
        assert "getTime" in BUILTIN_TOOLS
        assert isinstance(BUILTIN_TOOLS["getTime"], TimeTool)

    @patch("jarvis.tools.builtin.time_tool.format_time_context",
           return_value="Tuesday, July 01, 2025 at 13:00 EEST")
    @patch("requests.get")
    def test_run_with_city_success(self, mock_get, mock_fmt):
        """A named city works with Location Services disabled."""
        self.context.cfg.location_enabled = False
        geo_response = Mock()
        geo_response.status_code = 200
        geo_response.json.return_value = {
            "results": [{
                "name": "Thessaloniki",
                "admin1": "Central Macedonia",
                "country": "Greece",
                "timezone": "Europe/Athens",
            }]
        }
        geo_response.raise_for_status = Mock()
        mock_get.return_value = geo_response

        result = self.tool.run({"location": "Thessaloniki"}, self.context)

        assert isinstance(result, ToolExecutionResult)
        assert result.success is True
        assert "Thessaloniki" in result.reply_text
        assert "Tuesday, July 01, 2025 at 13:00 EEST" in result.reply_text
        # The geocoded zone must be what gets formatted — never the raw city
        # name, never a guess.
        mock_fmt.assert_called_once_with("Europe/Athens")

    @patch("jarvis.tools.builtin.time_tool.format_time_context",
           return_value="Tuesday, July 01, 2025 at 13:00 EEST")
    @patch("requests.get")
    def test_run_with_iana_zone_direct(self, mock_get, mock_fmt):
        """A bare IANA zone in the location arg needs no network call."""
        self.context.cfg.location_enabled = False
        result = self.tool.run({"location": "Europe/Athens"}, self.context)

        assert result.success is True
        assert "Europe/Athens" in result.reply_text
        mock_fmt.assert_called_once_with("Europe/Athens")
        mock_get.assert_not_called()

    @pytest.mark.parametrize("zone", ["Etc/GMT+5", "Etc/GMT-12", "Etc/GMT0"])
    @patch("requests.get", side_effect=AssertionError("Unexpected geocoding request"))
    def test_run_iana_zone_with_digits_stays_offline(self, mock_get: Mock, zone: str) -> None:
        result = self.tool.run({"location": zone}, self.context)

        assert result.success is True
        assert f"Current time in {zone}:" in result.reply_text
        mock_get.assert_not_called()

    @pytest.mark.parametrize("location", ["Not/A_Zone", "Etc/GMT+99"])
    @patch("requests.get")
    def test_run_unknown_zone_shape_geocodes(self, mock_get: Mock, location: str) -> None:
        """A slash-y string that is NOT a valid zone must geocode, not error."""
        geo_response = Mock()
        geo_response.status_code = 200
        geo_response.json.return_value = {
            "results": [{
                "name": "Atlantis",
                "country": "Atlantis",
                "timezone": "Atlantic/Reykjavik",
            }]
        }
        geo_response.raise_for_status = Mock()
        mock_get.return_value = geo_response

        result = self.tool.run({"location": location}, self.context)

        assert result.success is True
        assert "Atlantis" in result.reply_text
        mock_get.assert_called_once()

    @patch("requests.get")
    def test_run_location_not_found(self, mock_get):
        """Unknown places are reported honestly, not guessed at."""
        geo_response = Mock()
        geo_response.status_code = 200
        geo_response.json.return_value = {"results": []}
        geo_response.raise_for_status = Mock()
        mock_get.return_value = geo_response

        result = self.tool.run({"location": "Nonexistent Place XYZ"}, self.context)

        assert isinstance(result, ToolExecutionResult)
        assert result.success is False
        assert "could not find" in result.reply_text.lower()

    @patch("requests.get")
    def test_run_geocode_result_without_timezone(self, mock_get):
        """A geocode hit without a timezone field must fail cleanly."""
        geo_response = Mock()
        geo_response.status_code = 200
        geo_response.json.return_value = {
            "results": [{"name": "Somewhere", "country": "Nowhere"}]
        }
        geo_response.raise_for_status = Mock()
        mock_get.return_value = geo_response

        result = self.tool.run({"location": "Somewhere"}, self.context)

        assert result.success is False
        assert "timezone" in result.reply_text.lower()

    @patch("jarvis.tools.builtin.time_tool.format_time_context",
           return_value="Tuesday, July 01, 2025 at 13:00 EEST")
    @patch("jarvis.tools.builtin.time_tool.get_location_context_with_timezone",
           return_value=("some location context", "Europe/Istanbul"))
    def test_run_no_location_uses_geoip_zone(self, mock_loc, mock_fmt):
        """No location → prefer the user's GeoIP zone when one is known."""
        result = self.tool.run(None, self.context)

        assert result.success is True
        mock_fmt.assert_called_once_with("Europe/Istanbul")

    @patch("jarvis.tools.builtin.time_tool.format_time_context",
           return_value="Tuesday, July 01, 2025 at 13:00 EEST")
    @patch("jarvis.tools.builtin.time_tool.get_location_context_with_timezone",
           return_value=("some location context", None))
    def test_run_no_location_without_zone_falls_back_to_os(self, mock_loc, mock_fmt):
        """No location and no GeoIP zone → the OS local zone handles it."""
        result = self.tool.run({}, self.context)

        assert result.success is True
        mock_fmt.assert_called_once_with(None)

    @pytest.mark.parametrize("arguments", [None, {}, {"location": " "}])
    def test_disabled_location_uses_system_clock(self, monkeypatch, arguments):
        self.context.cfg.location_enabled = False
        self.context.cfg.location_ip_address = "192.0.2.42"
        geoip_lookups = []

        def synthetic_location(**kwargs):
            geoip_lookups.append(kwargs)
            return "Location: Synthetic city", "Asia/Tokyo"

        class SystemClock(datetime):
            def astimezone(self, tz=None):
                return super().astimezone(timezone.utc if tz is None else tz)

        instant = SystemClock(2026, 12, 17, 19, 30, tzinfo=timezone.utc)
        monkeypatch.setattr("jarvis.tools.builtin.time_tool.get_location_context_with_timezone", synthetic_location)
        monkeypatch.setattr(
            "jarvis.tools.builtin.time_tool.format_time_context",
            lambda zone: format_time_context(zone, now_utc=instant),
        )

        result = self.tool.run(arguments, self.context)

        assert result.success
        assert result.reply_text == f"Current time: {format_time_context(now_utc=instant)}"
        assert not geoip_lookups

    @pytest.mark.parametrize("failure,expected", [
        (requests.exceptions.Timeout("Connection timed out"), "taking too long"),
        (requests.exceptions.ConnectionError("Network error"), "unavailable"),
    ], ids=["timeout", "connection"])
    @patch("requests.get")
    def test_run_network_failure(self, mock_get, failure, expected):
        """Time lookup failures return an honest explanation without crashing."""
        mock_get.side_effect = failure
        result = self.tool.run({"location": "London"}, self.context)
        assert isinstance(result, ToolExecutionResult)
        assert result.success is False
        assert expected in result.reply_text.lower()
