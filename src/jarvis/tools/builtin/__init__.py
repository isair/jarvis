"""Builtin tools module.

This module contains all the built-in tools available to the Jarvis system.
Each tool is implemented using the common Tool interface for consistency.
"""

# Import all tool classes
from .screenshot import ScreenshotTool
from .web_search import WebSearchTool
from .local_files import LocalFilesTool
from .fetch_web_page import FetchWebPageTool
from .nutrition.log_meal import LogMealTool
from .nutrition.fetch_meals import FetchMealsTool
from .nutrition.delete_meal import DeleteMealTool
from .weather import WeatherTool
from .time_tool import TimeTool
from .system_tools import (
    SystemStatsTool,
    LaunchAppTool,
    SetVolumeTool,
    SetLightTool,
)
from .system_info import SystemInfoTool
from .timer import TimerTool
from .stop import StopTool

# Import supporting functions that may still be used elsewhere

__all__ = [
    # Tool classes
    'ScreenshotTool',
    'WebSearchTool',
    'LocalFilesTool',
    'FetchWebPageTool',
    'LogMealTool',
    'FetchMealsTool',
    'DeleteMealTool',
    'WeatherTool',
    'TimeTool',
    'SystemStatsTool',
    'SystemInfoTool',
    'LaunchAppTool',
    'SetVolumeTool',
    'SetLightTool',
    'TimerTool',
    'StopTool',
]
