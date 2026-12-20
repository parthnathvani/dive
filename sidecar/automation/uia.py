"""Fast Tier-1 Windows UI Automation (UIA) tree lookup (<12 ms scoped COM) with TTL cache."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

from vision.grounding import BoundingBox

IS_WINDOWS = sys.platform == "win32"

try:
    import comtypes
    import comtypes.client

    COMTYPES_AVAILABLE = True
except ImportError:
    comtypes = None  # type: ignore[assignment]
    COMTYPES_AVAILABLE = False
    logger.warning("comtypes not available")


# UIA Property IDs and TreeScope constants
TREESCOPE_SUBTREE = 7
TREESCOPE_CHILDREN = 2
UIA_CONTROL_TYPE_PROPERTY_ID = 30003
UIA_NAME_PROPERTY_ID = 30005
UIA_AUTOMATION_ID_PROPERTY_ID = 30011
UIA_CLASS_NAME_PROPERTY_ID = 30012
UIA_IS_ENABLED_PROPERTY_ID = 30010
UIA_IS_OFFSCREEN_PROPERTY_ID = 30022
UIA_BOUNDING_RECTANGLE_PROPERTY_ID = 30001
UIA_INVOKE_PATTERN_ID = 10000
UIA_VALUE_PATTERN_ID = 10002

CONTROL_TYPE_IDS: Dict[str, int] = {
    "button": 50000,
    "calendar": 50001,
    "checkbox": 50002,
    "combobox": 50003,
    "edit": 50004,
    "hyperlink": 50005,
    "image": 50006,
    "listitem": 50007,
    "list": 50008,
    "menu": 50009,
    "menubar": 50010,
    "menuitem": 50011,
    "progressbar": 50012,
    "radiobutton": 50013,
    "scrollbar": 50014,
    "slider": 50015,
    "spinner": 50016,
    "statusbar": 50017,
    "tab": 50018,
    "tabitem": 50019,
    "text": 50020,
    "toolbar": 50021,
    "tooltip": 50022,
    "tree": 50023,
    "treeitem": 50024,
    "custom": 50025,
    "group": 50026,
    "thumb": 50027,
    "datagrid": 50028,
    "dataitem": 50029,
    "document": 50030,
    "splitbutton": 50031,
    "window": 50032,
    "pane": 50033,
    "header": 50034,
    "headeritem": 50035,
    "table": 50036,
    "titlebar": 50037,
    "separator": 50038,
}
CONTROL_TYPE_NAMES: Dict[int, str] = {v: k.capitalize() for k, v in CONTROL_TYPE_IDS.items()}

BROWSER_PROCESS_NAMES = frozenset({"chrome.exe", "msedge.exe", "chrome", "msedge"})


@dataclass
class WindowInfo:
    """Metadata about a Win32 desktop window."""

    hwnd: int
    title: str
    class_name: str
    process_name: str
    pid: int
    rect: Optional[BoundingBox] = None

    @property
    def is_browser(self) -> bool:
        return self.process_name.lower() in BROWSER_PROCESS_NAMES


@dataclass
class UIAElement:
    """UI Automation element wrapper with screen coordinates and timing telemetry."""

    automation_id: str = ""
    name: str = ""
    class_name: str = ""
    control_type: str = ""
    bounding_rect: Optional[Dict[str, int]] = None
    is_enabled: bool = True
    is_visible: bool = True
    hwnd: int = 0
    lookup_ms: float = 0.0
    from_cache: bool = False
    element: Any = None

    @property
    def bbox(self) -> Optional[BoundingBox]:
        if not self.bounding_rect:
            return None
        left = int(self.bounding_rect["left"])
        top = int(self.bounding_rect["top"])
        right = int(self.bounding_rect["right"])
        bottom = int(self.bounding_rect["bottom"])
        if right <= left or bottom <= top:
            return None
        return BoundingBox(left=left, top=top, right=right, bottom=bottom)

    @property
    def center(self) -> Optional[Tuple[int, int]]:
        box = self.bbox
        return box.center if box is not None else None

    def to_dict(self) -> dict:
        return {
            "automation_id": self.automation_id,
            "name": self.name,
            "class_name": self.class_name,
            "control_type": self.control_type,
            "bounding_rect": self.bounding_rect,
            "is_enabled": self.is_enabled,
            "is_visible": self.is_visible,
            "hwnd": self.hwnd,
            "lookup_ms": self.lookup_ms,
            "from_cache": self.from_cache,
        }


def _get_win32_apis():
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL

    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return user32, kernel32


def get_foreground_hwnd() -> int:
    """Return current Win32 foreground HWND (0 on non-Windows)."""
    if not IS_WINDOWS:
        return 0
    try:
        user32, _ = _get_win32_apis()
        return int(user32.GetForegroundWindow() or 0)
    except Exception:
        return 0


def find_window_by_title(title_substring: str, visible_only: bool = True) -> int:
    """Find the first matching Win32 top-level window HWND by case-insensitive title substring."""
    if not IS_WINDOWS or not title_substring:
        return 0
    needle = title_substring.lower()
    user32, _ = _get_win32_apis()
    matched_hwnd = 0

    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        nonlocal matched_hwnd
        if visible_only and not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, len(buf))
        if needle in buf.value.lower():
            matched_hwnd = int(hwnd)
            return False
        return True

    user32.EnumWindows(EnumWindowsProc(_callback), 0)
    return matched_hwnd


def get_window_info(hwnd: int) -> Optional[WindowInfo]:
    """Read title, class name, process name, PID, and bounds for `hwnd`."""
    if not IS_WINDOWS or not hwnd:
        return None
    user32, kernel32 = _get_win32_apis()
    if not user32.IsWindow(wintypes.HWND(hwnd)):
        return None

    title_buf = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(wintypes.HWND(hwnd), title_buf, len(title_buf))

    class_buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(wintypes.HWND(hwnd), class_buf, len(class_buf))

    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
    process_name = ""
    if pid.value:
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if handle:
            try:
                exe_buf = ctypes.create_unicode_buffer(1024)
                size = wintypes.DWORD(len(exe_buf))
                if kernel32.QueryFullProcessImageNameW(handle, 0, exe_buf, ctypes.byref(size)):
                    process_name = os.path.basename(exe_buf.value)
            finally:
                kernel32.CloseHandle(handle)

    rect_struct = wintypes.RECT()
    bbox: Optional[BoundingBox] = None
    if user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect_struct)):
        if rect_struct.right > rect_struct.left and rect_struct.bottom > rect_struct.top:
            bbox = BoundingBox(
                rect_struct.left, rect_struct.top, rect_struct.right, rect_struct.bottom
            )

    return WindowInfo(
        hwnd=int(hwnd),
        title=title_buf.value,
        class_name=class_buf.value,
        process_name=process_name,
        pid=int(pid.value),
        rect=bbox,
    )


def _rect_tuple_to_dict(rect_tuple: Tuple[float, float, float, float]) -> Optional[Dict[str, int]]:
    left, top, right, bottom = (int(round(v)) for v in rect_tuple)
    if right <= left or bottom <= top:
        return None
    return {
        "left": left,
        "top": top,
        "right": right,
        "bottom": bottom,
        "width": right - left,
        "height": bottom - top,
    }


def _rect_struct_to_dict(rect: Any) -> Optional[Dict[str, int]]:
    left, top, right, bottom = int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
    if right <= left or bottom <= top:
        return None
    return {
        "left": left,
        "top": top,
        "right": right,
        "bottom": bottom,
        "width": right - left,
        "height": bottom - top,
    }


class UIAutomation:
    """
    Windows UI Automation interface optimized for <12 ms scoped tree lookups.

    Uses a dedicated STA COM worker thread with `IUIAutomation.ElementFromHandle` and
    cached COM property lookups, plus a short-lived TTL cache and pywinauto fallback.
    """

    def __init__(self, cache_ttl_s: float = 0.25):
        self.cache_ttl_s = cache_ttl_s
        self.uia: Any = None
        self._uia_mod: Any = None
        self.desktop: Any = None
        self._com_executor: Optional[ThreadPoolExecutor] = None
        self._cache: Dict[Tuple[Any, ...], Tuple[float, UIAElement]] = {}
        self.backend_name: str = "uninitialized"

    async def initialize(self) -> None:
        """Initialize COM IUIAutomation on a dedicated STA thread (primary) or pywinauto."""
        if IS_WINDOWS and COMTYPES_AVAILABLE:
            try:
                self._com_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="skydive-uia-sta"
                )
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(self._com_executor, self._init_com_sta)
                self.backend_name = "comtypes"
                logger.info("UI Automation initialized via dedicated STA comtypes CUIAutomation")
                return
            except Exception as exc:
                logger.warning(f"comtypes UIA init failed: {exc}")
                self._shutdown_executor()

        if IS_WINDOWS:
            try:
                from pywinauto import Desktop

                self.desktop = Desktop(backend="uia")
                self.backend_name = "pywinauto"
                logger.info("UI Automation initialized via pywinauto")
                return
            except Exception as exc:
                logger.warning(f"pywinauto UIA failed: {exc}")

        self.backend_name = "unavailable"
        logger.warning("No UI Automation backend available")

    def _init_com_sta(self) -> None:
        comtypes.CoInitialize()
        self._uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
        from comtypes.gen.UIAutomationClient import CUIAutomation, IUIAutomation

        self.uia = comtypes.client.CreateObject(CUIAutomation, interface=IUIAutomation)
        # Warm root element once during init so subsequent scoped HWND queries stay < 12 ms.
        _ = self.uia.GetRootElement()

    def clear_cache(self) -> None:
        self._cache.clear()

    async def find_element(
        self,
        automation_id: str = "",
        name: str = "",
        class_name: str = "",
        control_type: str = "",
        parent: Optional[UIAElement] = None,
        hwnd: Optional[int] = None,
        use_cache: bool = True,
    ) -> Optional[UIAElement]:
        """Find a single UI element scoped to `hwnd` (or foreground window if omitted)."""
        t0 = time.perf_counter()
        resolved_hwnd = hwnd if hwnd is not None else (0 if parent else get_foreground_hwnd())
        cache_key = (
            resolved_hwnd,
            automation_id,
            name,
            class_name,
            control_type.lower(),
            id(parent.element) if parent and parent.element else 0,
        )

        if use_cache:
            cached = self._get_cached(cache_key)
            if cached is not None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return UIAElement(
                    automation_id=cached.automation_id,
                    name=cached.name,
                    class_name=cached.class_name,
                    control_type=cached.control_type,
                    bounding_rect=dict(cached.bounding_rect) if cached.bounding_rect else None,
                    is_enabled=cached.is_enabled,
                    is_visible=cached.is_visible,
                    hwnd=cached.hwnd,
                    lookup_ms=elapsed_ms,
                    from_cache=True,
                    element=cached.element,
                )

        found: Optional[UIAElement] = None
        if self.uia is not None and self._com_executor is not None:
            loop = asyncio.get_running_loop()
            found = await loop.run_in_executor(
                self._com_executor,
                self._find_com_sync,
                automation_id,
                name,
                class_name,
                control_type,
                parent,
                resolved_hwnd,
            )
        elif self.desktop is not None:
            found = await self._find_pywinauto(
                automation_id, name, class_name, control_type, parent, resolved_hwnd
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if found is not None:
            found.lookup_ms = elapsed_ms
            if use_cache:
                self._cache[cache_key] = (time.monotonic() + self.cache_ttl_s, found)
        return found

    async def find_elements(
        self,
        automation_id: str = "",
        name: str = "",
        class_name: str = "",
        control_type: str = "",
        parent: Optional[UIAElement] = None,
        hwnd: Optional[int] = None,
        limit: int = 32,
    ) -> List[UIAElement]:
        """Find matching UI elements scoped to `hwnd`."""
        t0 = time.perf_counter()
        resolved_hwnd = hwnd if hwnd is not None else (0 if parent else get_foreground_hwnd())
        results: List[UIAElement] = []

        if self.uia is not None and self._com_executor is not None:
            loop = asyncio.get_running_loop()
            results = await loop.run_in_executor(
                self._com_executor,
                self._find_all_com_sync,
                automation_id,
                name,
                class_name,
                control_type,
                parent,
                resolved_hwnd,
                limit,
            )
        elif self.desktop is not None:
            results = await self._find_all_pywinauto(
                automation_id, name, class_name, control_type, parent, resolved_hwnd
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        for item in results:
            item.lookup_ms = elapsed_ms
        return results

    def _get_cached(self, key: Tuple[Any, ...]) -> Optional[UIAElement]:
        entry = self._cache.get(key)
        if entry is None:
            return None
        expires_at, elem = entry
        if time.monotonic() > expires_at:
            self._cache.pop(key, None)
            return None
        if elem.hwnd and IS_WINDOWS and not ctypes.windll.user32.IsWindow(wintypes.HWND(elem.hwnd)):
            self._cache.pop(key, None)
            return None
        return elem

    def _build_com_condition(
        self,
        automation_id: str,
        name: str,
        class_name: str,
        control_type: str,
    ) -> Any:
        conditions: List[Any] = []
        if automation_id:
            conditions.append(
                self.uia.CreatePropertyCondition(UIA_AUTOMATION_ID_PROPERTY_ID, automation_id)
            )
        if name:
            conditions.append(self.uia.CreatePropertyCondition(UIA_NAME_PROPERTY_ID, name))
        if class_name:
            conditions.append(
                self.uia.CreatePropertyCondition(UIA_CLASS_NAME_PROPERTY_ID, class_name)
            )
        if control_type:
            ct_id = CONTROL_TYPE_IDS.get(control_type.lower())
            if ct_id is None:
                # Unknown control types must fail to match rather than degrading to TrueCondition.
                return None
            conditions.append(
                self.uia.CreatePropertyCondition(UIA_CONTROL_TYPE_PROPERTY_ID, ct_id)
            )

        if not conditions:
            return self.uia.CreateTrueCondition()
        cond = conditions[0]
        for extra in conditions[1:]:
            cond = self.uia.CreateAndCondition(cond, extra)
        return cond

    def _build_cache_request(self) -> Any:
        cache_req = self.uia.CreateCacheRequest()
        for prop_id in (
            UIA_AUTOMATION_ID_PROPERTY_ID,
            UIA_NAME_PROPERTY_ID,
            UIA_CLASS_NAME_PROPERTY_ID,
            UIA_CONTROL_TYPE_PROPERTY_ID,
            UIA_IS_ENABLED_PROPERTY_ID,
            UIA_IS_OFFSCREEN_PROPERTY_ID,
            UIA_BOUNDING_RECTANGLE_PROPERTY_ID,
        ):
            cache_req.AddProperty(prop_id)
        return cache_req

    def _resolve_com_scope_root(
        self, parent: Optional[UIAElement], hwnd: int
    ) -> Any:
        if parent is not None and parent.element is not None:
            return parent.element
        if hwnd:
            try:
                el = self.uia.ElementFromHandle(wintypes.HWND(hwnd))
                if el is not None:
                    return el
            except Exception as exc:
                logger.debug(f"ElementFromHandle({hwnd}) failed: {exc}")
                return None
        return self.uia.GetRootElement()

    def _find_com_sync(
        self,
        automation_id: str,
        name: str,
        class_name: str,
        control_type: str,
        parent: Optional[UIAElement],
        hwnd: int,
    ) -> Optional[UIAElement]:
        try:
            condition = self._build_com_condition(automation_id, name, class_name, control_type)
            if condition is None:
                return None
            root = self._resolve_com_scope_root(parent, hwnd)
            if root is None:
                return None
            cache_req = self._build_cache_request()
            scope = TREESCOPE_SUBTREE if (hwnd or parent) else TREESCOPE_CHILDREN
            raw_el = root.FindFirstBuildCache(scope, condition, cache_req)
            if raw_el is not None:
                return self._wrap_com_element(raw_el, hwnd=hwnd, cached=True)
        except Exception as exc:
            logger.debug(f"comtypes UIA find failed: {exc}")
        return None

    def _find_all_com_sync(
        self,
        automation_id: str,
        name: str,
        class_name: str,
        control_type: str,
        parent: Optional[UIAElement],
        hwnd: int,
        limit: int,
    ) -> List[UIAElement]:
        try:
            condition = self._build_com_condition(automation_id, name, class_name, control_type)
            if condition is None:
                return []
            root = self._resolve_com_scope_root(parent, hwnd)
            if root is None:
                return []
            cache_req = self._build_cache_request()
            scope = TREESCOPE_SUBTREE if (hwnd or parent) else TREESCOPE_CHILDREN
            arr = root.FindAllBuildCache(scope, condition, cache_req)
            if arr is None:
                return []
            count = min(int(arr.Length), max(1, limit))
            return [
                self._wrap_com_element(arr.GetElement(i), hwnd=hwnd, cached=True)
                for i in range(count)
            ]
        except Exception as exc:
            logger.debug(f"comtypes UIA find_all failed: {exc}")
            return []

    def _wrap_com_element(self, raw_el: Any, hwnd: int = 0, cached: bool = False) -> UIAElement:
        if cached:
            auto_id = raw_el.CachedAutomationId or ""
            el_name = raw_el.CachedName or ""
            cls_name = raw_el.CachedClassName or ""
            ct_id = int(raw_el.CachedControlType or 0)
            is_enabled = bool(raw_el.CachedIsEnabled)
            is_offscreen = bool(raw_el.CachedIsOffscreen)
            rect_dict = _rect_struct_to_dict(raw_el.CachedBoundingRectangle)
        else:
            auto_id = raw_el.CurrentAutomationId or ""
            el_name = raw_el.CurrentName or ""
            cls_name = raw_el.CurrentClassName or ""
            ct_id = int(raw_el.CurrentControlType or 0)
            is_enabled = bool(raw_el.CurrentIsEnabled)
            is_offscreen = bool(raw_el.CurrentIsOffscreen)
            rect_dict = _rect_struct_to_dict(raw_el.CurrentBoundingRectangle)

        return UIAElement(
            automation_id=str(auto_id),
            name=str(el_name),
            class_name=str(cls_name),
            control_type=CONTROL_TYPE_NAMES.get(ct_id, str(ct_id)),
            bounding_rect=rect_dict,
            is_enabled=is_enabled,
            is_visible=not is_offscreen,
            hwnd=hwnd,
            element=raw_el,
        )

    def _query_pywinauto(
        self,
        automation_id: str,
        name: str,
        class_name: str,
        control_type: str,
        parent: Optional[UIAElement],
        hwnd: int,
    ) -> List[Any]:
        criteria: Dict[str, Any] = {}
        if automation_id:
            criteria["auto_id"] = automation_id
        if name:
            criteria["title"] = name
        if class_name:
            criteria["class_name"] = class_name
        if control_type:
            criteria["control_type"] = control_type

        if parent and parent.element:
            root = parent.element
        elif hwnd:
            root = self.desktop.window(handle=hwnd)
        else:
            # pywinauto Desktop exposes .windows(), not .descendants()
            return list(self.desktop.windows(**criteria)) if criteria else []

        return list(root.descendants(**criteria))

    async def _find_pywinauto(
        self,
        automation_id: str,
        name: str,
        class_name: str,
        control_type: str,
        parent: Optional[UIAElement],
        hwnd: int,
    ) -> Optional[UIAElement]:
        try:
            elements = self._query_pywinauto(
                automation_id, name, class_name, control_type, parent, hwnd
            )
            if elements:
                return self._wrap_pywinauto_element(elements[0], hwnd=hwnd)
        except Exception as exc:
            logger.debug(f"pywinauto find failed: {exc}")
        return None

    async def _find_all_pywinauto(
        self,
        automation_id: str,
        name: str,
        class_name: str,
        control_type: str,
        parent: Optional[UIAElement],
        hwnd: int,
    ) -> List[UIAElement]:
        try:
            elements = self._query_pywinauto(
                automation_id, name, class_name, control_type, parent, hwnd
            )
            return [self._wrap_pywinauto_element(el, hwnd=hwnd) for el in elements]
        except Exception as exc:
            logger.debug(f"pywinauto find_all failed: {exc}")
            return []

    def _wrap_pywinauto_element(self, element: Any, hwnd: int = 0) -> UIAElement:
        try:
            rect = element.rectangle()
            bounding_rect = _rect_tuple_to_dict((rect.left, rect.top, rect.right, rect.bottom))
        except Exception:
            bounding_rect = None

        return UIAElement(
            automation_id=element.element_info.automation_id or "",
            name=element.element_info.name or "",
            class_name=element.element_info.class_name or "",
            control_type=element.element_info.control_type or "",
            bounding_rect=bounding_rect,
            is_enabled=bool(element.is_enabled()),
            is_visible=bool(element.is_visible()),
            hwnd=hwnd,
            element=element,
        )

    async def click_element(self, element: UIAElement) -> bool:
        """Invoke a UIA element via COM InvokePattern or pywinauto click."""
        if element.element is None:
            return False
        if self._com_executor is not None and self.uia is not None:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self._com_executor, self._invoke_com_sync, element.element)
        if hasattr(element.element, "click"):
            try:
                element.element.click()
                return True
            except Exception as exc:
                logger.error(f"Click failed: {exc}")
        return False

    def _invoke_com_sync(self, raw_el: Any) -> bool:
        try:
            from comtypes.gen.UIAutomationClient import IUIAutomationInvokePattern

            pattern = raw_el.GetCurrentPattern(UIA_INVOKE_PATTERN_ID)
            if pattern is not None:
                invoke_pat = pattern.QueryInterface(IUIAutomationInvokePattern)
                invoke_pat.Invoke()
                return True
        except Exception as exc:
            logger.debug(f"COM InvokePattern failed: {exc}")
        return False

    async def get_element_text(self, element: UIAElement) -> str:
        """Get text from a UI element."""
        if element.element and hasattr(element.element, "window_text"):
            try:
                return str(element.element.window_text())
            except Exception:
                pass
        return element.name

    def _shutdown_executor(self) -> None:
        if self._com_executor is not None:
            self._com_executor.shutdown(wait=False)
            self._com_executor = None

    async def shutdown(self) -> None:
        """Cleanup COM STA thread and caches."""
        self.clear_cache()
        self.uia = None
        self.desktop = None
        self._shutdown_executor()
        logger.info("UI Automation shutdown")
