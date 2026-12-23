#!/usr/bin/env python3
"""GTK4 Wayland layer-shell overlay HUD (status badge, reply popup, and
click-through agent cursor; auto-preloads `libgtk4-layer-shell.so.0`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import urllib.request

LAYER_SHELL_LIB = "/usr/lib/libgtk4-layer-shell.so.0"
if (
    os.path.exists(LAYER_SHELL_LIB)
    and LAYER_SHELL_LIB not in os.environ.get("LD_PRELOAD", "")
):
    env = os.environ.copy()
    prev = env.get("LD_PRELOAD", "")
    env["LD_PRELOAD"] = f"{LAYER_SHELL_LIB}:{prev}" if prev else LAYER_SHELL_LIB
    os.execve(sys.executable, [sys.executable, *sys.argv], env)

import cairo
import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Gtk4LayerShell", "1.0")
from gi.repository import Gdk, GLib, Gtk, Gtk4LayerShell

CSS = """
window.mc-window,
window.mc-window.background,
window.mc-window > overlay,
window.mc-window > drawingarea {
    background: transparent;
    background-color: rgba(0, 0, 0, 0);
    background-image: none;
    border: none;
    box-shadow: none;
}

.bubble-wrap,
.status-wrap {
    padding: 14px 12px 12px 14px;
    background: transparent;
}

.status-wrap {
    padding: 6px 10px 8px 10px;
}

/* Classic Minecraft obsidian tooltip panel with enchanted amethyst-diamond bevel */
.mc-tooltip {
    background-color: rgba(16, 11, 24, 0.95);
    color: #f8fafc;
    border-radius: 2px;
    border: 3px solid #2b1d4a;
    outline: 2px solid #09060e;
    padding: 12px 22px;
    box-shadow:
        inset 0 2px 0 rgba(114, 78, 198, 0.62),
        inset 0 -2px 0 rgba(36, 20, 66, 0.9),
        inset 2px 0 0 rgba(94, 62, 168, 0.45),
        inset -2px 0 0 rgba(36, 20, 66, 0.9),
        0 10px 24px rgba(0, 0, 0, 0.55);
}

.mc-tooltip-multiline {
    padding: 13px 22px;
}

.mc-text {
    color: #f8fafc;
    font-family: "JetBrains Mono", "Fira Code", "DejaVu Sans Mono", monospace;
    font-size: 17px;
    font-weight: 700;
    letter-spacing: 0.01em;
    text-shadow: 2px 2px 0px #09060e;
}

/* Pulsing miniature Minecraft diamond/emerald voxel cube beside the tooltip */
.mc-cube {
    background-image: linear-gradient(135deg, #9ffdf8 0%, #3ee0d8 48%, #168f96 100%);
    border-radius: 2px;
    border: 2px solid #09060e;
    box-shadow:
        inset 2px 2px 0 rgba(255, 255, 255, 0.6),
        inset -2px -2px 0 rgba(10, 64, 72, 0.8),
        0 4px 12px rgba(62, 224, 216, 0.35);
    min-width: 22px;
    min-height: 22px;
    margin-left: 10px;
    transition: opacity 260ms ease;
}

.mc-cube.dim {
    opacity: 0.52;
}

.mc-close {
    background-color: #2b2736;
    color: #e2e8f0;
    border-radius: 2px;
    min-width: 20px;
    min-height: 20px;
    padding: 0;
    border: 2px solid #09060e;
    box-shadow: inset 1px 1px 0 rgba(255, 255, 255, 0.2);
    font-family: "JetBrains Mono", monospace;
    font-size: 11px;
    font-weight: 800;
}

.mc-close:hover {
    background-color: #ef4444;
    color: #ffffff;
}

/* Top-center Minecraft stone/obsidian status bar */
.mc-status-pill {
    background-color: rgba(16, 11, 24, 0.96);
    color: #f8fafc;
    border-radius: 2px;
    border: 2px solid #4c3a7a;
    outline: 2px solid #09060e;
    padding: 6px 14px;
    box-shadow:
        inset 0 2px 0 rgba(126, 94, 214, 0.55),
        inset 0 -2px 0 rgba(28, 16, 52, 0.9),
        0 6px 18px rgba(0, 0, 0, 0.6);
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 13px;
    font-weight: 700;
    text-shadow: 2px 2px 0px #000000;
}

.mc-led {
    background-color: #4ade80;
    border-radius: 1px;
    border: 1px solid #09060e;
    box-shadow: 0 0 6px rgba(74, 222, 128, 0.75);
    min-width: 9px;
    min-height: 9px;
    margin-left: 8px;
}

.mc-led.thinking {
    background-color: #3ee0d8;
    box-shadow: 0 0 8px rgba(62, 224, 216, 0.85);
}
"""

# 11x13 pixel-art Minecraft Diamond Pointer sprite:
# 'B' = obsidian outline, 'L' = bright diamond highlight,
# 'D' = diamond cyan fill, 'S' = deep teal facet shadow
PIXEL_CURSOR_SPRITE = (
    "B..........",
    "BB.........",
    "BLB........",
    "BLDB.......",
    "BLDDB......",
    "BLDDDB.....",
    "BLDDSDB....",
    "BLDDSSDB...",
    "BLDDSSSSB..",
    "BLDBBBBBB..",
    "B.BSB......",
    "..BSB......",
    "...BB......",
)

PIXEL_COLORS = {
    "B": (0.04, 0.03, 0.07, 0.98),  # Obsidian outline
    "L": (0.72, 1.00, 0.98, 0.98),  # Bright diamond edge
    "D": (0.24, 0.88, 0.85, 0.98),  # Minecraft diamond cyan
    "S": (0.09, 0.56, 0.60, 0.98),  # Deep diamond shadow
}


class SuperfluidOverlay(Gtk.Application):
    def __init__(
        self,
        server: str,
        demo_text: str | None = None,
        demo_seconds: float = 0.0,
        demo_cursor: bool = False,
    ) -> None:
        super().__init__(application_id=f"ai.superfluid.overlay.p{os.getpid()}")
        self.server = server.rstrip("/")
        self.demo_text = demo_text
        self.demo_seconds = demo_seconds
        self.demo_cursor = demo_cursor

        self.bubble_win: Gtk.ApplicationWindow | None = None
        self.status_win: Gtk.ApplicationWindow | None = None
        self.cursor_win: Gtk.ApplicationWindow | None = None
        self.cursor_area: Gtk.DrawingArea | None = None
        self.pill_box: Gtk.Box | None = None
        self.text_label: Gtk.Label | None = None
        self.cube: Gtk.Box | None = None
        self.status_label: Gtk.Label | None = None
        self.status_led: Gtk.Box | None = None

        self._full_text = ""
        self._shown_chars = 0
        self._type_source: int | None = None
        self._hide_source: int | None = None
        self._pulse_dim = False
        self._mic_active = False
        self._stop = threading.Event()

        # Custom Minecraft diamond active cursor animation state (normalized 0..1).
        self._cursor_visible = False
        self._cursor_active = False
        self._cursor_x = 0.5
        self._cursor_y = 0.5
        self._target_x = 0.5
        self._target_y = 0.5
        self._cursor_hide_at = 0.0
        self._ripples: list[tuple[float, float, float]] = []
        self._drag_trail: tuple[float, float, float, float, float] | None = None

    def do_activate(self) -> None:
        provider = Gtk.CssProvider()
        provider.load_from_data(CSS.encode())
        display = Gdk.Display.get_default()
        if display is not None:
            Gtk.StyleContext.add_provider_for_display(
                display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
            )

        self._build_cursor_window()
        self._build_bubble_window()
        self._build_status_window()
        GLib.timeout_add(480, self._pulse_cube)
        GLib.timeout_add(16, self._tick_cursor)

        if self.demo_text or self.demo_cursor:
            if self.demo_text:
                self.show_bubble(
                    self.demo_text, ttl_ms=max(4000, int(self.demo_seconds * 1000))
                )
            self.show_status("Listening", thinking=False)
            if self.demo_cursor:
                self.move_agent_cursor(0.62, 0.44, ripple=True, hold_s=max(3.5, self.demo_seconds))
            if self.demo_seconds > 0:
                GLib.timeout_add(int(self.demo_seconds * 1000), self._shutdown)
        else:
            threading.Thread(
                target=self._emit_telemetry,
                args=(
                    "OVERLAY_START",
                    {
                        "layer_shell": bool(Gtk4LayerShell.is_supported()),
                        "theme": "minecraft_voxel",
                        "custom_cursor": True,
                        "pid": os.getpid(),
                    },
                ),
                daemon=True,
            ).start()
            threading.Thread(target=self._poll_loop, daemon=True).start()

    def _emit_telemetry(self, event: str, data: dict) -> None:
        payload = {"component": "overlay_hud", "event": event, **data}
        try:
            req = urllib.request.Request(
                f"{self.server}/telemetry",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0):
                return
        except Exception:
            try:
                os.makedirs("logs", exist_ok=True)
                with open("logs/services.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"unix_ms": int(time.time() * 1000), **payload}) + "\n")
            except Exception:
                pass

    def _make_passthrough(self, win: Gtk.ApplicationWindow) -> None:
        surface = win.get_surface()
        if surface is not None:
            surface.set_input_region(cairo.Region())

    def _build_cursor_window(self) -> None:
        win = Gtk.ApplicationWindow(application=self)
        win.add_css_class("mc-window")
        win.remove_css_class("background")
        win.set_decorated(False)
        win.set_resizable(False)
        win.set_can_target(False)
        if Gtk4LayerShell.is_supported():
            Gtk4LayerShell.init_for_window(win)
            Gtk4LayerShell.set_namespace(win, "superfluid-cursor")
            Gtk4LayerShell.set_layer(win, Gtk4LayerShell.Layer.OVERLAY)
            Gtk4LayerShell.set_keyboard_mode(win, Gtk4LayerShell.KeyboardMode.NONE)
            Gtk4LayerShell.set_exclusive_zone(win, -1)
            for edge in (
                Gtk4LayerShell.Edge.TOP,
                Gtk4LayerShell.Edge.BOTTOM,
                Gtk4LayerShell.Edge.LEFT,
                Gtk4LayerShell.Edge.RIGHT,
            ):
                Gtk4LayerShell.set_anchor(win, edge, True)

        area = Gtk.DrawingArea()
        area.set_can_target(False)
        area.set_hexpand(True)
        area.set_vexpand(True)
        display = Gdk.Display.get_default()
        if display is not None:
            monitors = display.get_monitors()
            if monitors.get_n_items() > 0:
                mon = monitors.get_item(0)
                if mon is not None:
                    geo = mon.get_geometry()
                    area.set_content_width(geo.width)
                    area.set_content_height(geo.height)
                    win.set_default_size(geo.width, geo.height)
        area.set_draw_func(self._draw_cursor)
        win.set_child(area)
        win.connect("map", lambda w: self._make_passthrough(w))
        win.connect("realize", lambda w: self._make_passthrough(w))

        self.cursor_win = win
        self.cursor_area = area

    def _draw_cursor(
        self, _area: Gtk.DrawingArea, cr: cairo.Context, width: int, height: int
    ) -> None:
        if not self._cursor_visible or width <= 0 or height <= 0:
            return
        now = time.monotonic()
        cx = round(self._cursor_x * width)
        cy = round(self._cursor_y * height)
        pulse = 0.5 + 0.5 * math.sin(now * 6.5)

        alpha = 1.0
        if not self._cursor_active and self._cursor_hide_at > 0:
            rem = self._cursor_hide_at - now
            if rem < 0.35:
                alpha = max(0.0, rem / 0.35)

        # 1. Stepped voxel diamond drag trail (Excalidraw / sliders / select).
        if self._drag_trail is not None:
            x1, y1, x2, y2, t0 = self._drag_trail
            age = now - t0
            if age < 0.85:
                ta = (1.0 - age / 0.85) * 0.82 * alpha
                sx, sy = x1 * width, y1 * height
                ex, ey = x2 * width, y2 * height
                steps = max(4, int(math.hypot(ex - sx, ey - sy) / 14))
                cr.save()
                for idx in range(steps + 1):
                    frac = idx / steps
                    px = round((sx + (ex - sx) * frac) / 4.0) * 4.0
                    py = round((sy + (ey - sy) * frac) / 4.0) * 4.0
                    cr.set_source_rgba(0.24, 0.88, 0.85, ta)
                    cr.rectangle(px - 3, py - 3, 6, 6)
                    cr.fill()
                cr.restore()
            else:
                self._drag_trail = None

        # 2. Expanding square pixel-art click ripples.
        kept: list[tuple[float, float, float]] = []
        for rx, ry, t0 in self._ripples:
            age = now - t0
            if age < 0.52:
                kept.append((rx, ry, t0))
                prog = age / 0.52
                half = round((8.0 + prog * 28.0) / 2.0) * 2.0
                ra = (1.0 - prog) * 0.9 * alpha
                px = round(rx * width)
                py = round(ry * height)
                cr.save()
                cr.set_line_width(2.0)
                cr.set_source_rgba(0.24, 0.88, 0.85, ra)
                cr.rectangle(px - half, py - half, half * 2, half * 2)
                cr.stroke()
                # Tiny emerald corner pixels on the expanding square ripple.
                cr.set_source_rgba(0.29, 0.87, 0.50, ra)
                for ox in (-half - 2, half - 2):
                    for oy in (-half - 2, half - 2):
                        cr.rectangle(px + ox, py + oy, 4, 4)
                        cr.fill()
                cr.restore()
        self._ripples = kept

        # 3. Pulsing Minecraft enchanted square pixel aura + floating corner glints.
        box_half = round(13.0 + pulse * 4.0)
        cr.save()
        cr.set_source_rgba(0.24, 0.88, 0.85, (0.14 + 0.12 * pulse) * alpha)
        cr.rectangle(cx - box_half, cy - box_half, box_half * 2, box_half * 2)
        cr.fill()
        cr.set_line_width(2.0)
        cr.set_source_rgba(0.45, 0.94, 0.92, (0.55 + 0.35 * pulse) * alpha)
        cr.rectangle(cx - box_half, cy - box_half, box_half * 2, box_half * 2)
        cr.stroke()

        # Enchanted emerald/diamond pixel sparkles orbiting the corners.
        spark = round(box_half + 4.0)
        cr.set_source_rgba(0.72, 1.0, 0.98, (0.45 + 0.5 * pulse) * alpha)
        for ox, oy in ((-spark, -spark), (spark - 3, -spark), (-spark, spark - 3), (spark - 3, spark - 3)):
            cr.rectangle(cx + ox, cy + oy, 3, 3)
            cr.fill()

        # 4. Chunky Minecraft Diamond Pixel-Art Cursor Sprite (2.5 px per voxel).
        px_sz = 2.5
        for row_i, row in enumerate(PIXEL_CURSOR_SPRITE):
            for col_i, ch in enumerate(row):
                col = PIXEL_COLORS.get(ch)
                if col is None:
                    continue
                cr.set_source_rgba(col[0], col[1], col[2], col[3] * alpha)
                cr.rectangle(cx + col_i * px_sz, cy + row_i * px_sz, px_sz + 0.2, px_sz + 0.2)
                cr.fill()
        cr.restore()

    def move_agent_cursor(
        self,
        nx: float,
        ny: float,
        ripple: bool = False,
        hold_s: float = 2.0,
        drag_from: tuple[float, float] | None = None,
    ) -> None:
        now = time.monotonic()
        if not self._cursor_visible:
            self._cursor_x = nx
            self._cursor_y = ny
        if drag_from is not None:
            self._cursor_x, self._cursor_y = drag_from
            self._drag_trail = (drag_from[0], drag_from[1], nx, ny, now)
        self._target_x = max(0.0, min(1.0, nx))
        self._target_y = max(0.0, min(1.0, ny))
        if ripple:
            self._ripples.append((self._target_x, self._target_y, now))
        self._cursor_visible = True
        self._cursor_hide_at = max(self._cursor_hide_at, now + hold_s)
        if self.cursor_win is not None:
            if not self.cursor_win.get_visible():
                self.cursor_win.set_visible(True)
                self.cursor_win.present()
            self._make_passthrough(self.cursor_win)
        if self.cursor_area is not None:
            self.cursor_area.queue_draw()

    def set_agent_cursor_active(self, active: bool) -> None:
        self._cursor_active = active
        if active:
            self._cursor_visible = True
            self._cursor_hide_at = time.monotonic() + 2.5
            if self.cursor_win is not None:
                if not self.cursor_win.get_visible():
                    self.cursor_win.set_visible(True)
                    self.cursor_win.present()
                self._make_passthrough(self.cursor_win)
        else:
            self._cursor_hide_at = time.monotonic() + 1.4

    def _tick_cursor(self) -> bool:
        if not self._cursor_visible:
            return True
        now = time.monotonic()
        self._cursor_x += (self._target_x - self._cursor_x) * 0.34
        self._cursor_y += (self._target_y - self._cursor_y) * 0.34
        if not self._cursor_active and now >= self._cursor_hide_at and not self._ripples:
            self._cursor_visible = False
            if self.cursor_win is not None:
                self.cursor_win.set_visible(False)
            return True
        if self.cursor_area is not None:
            self.cursor_area.queue_draw()
        return True

    def _build_bubble_window(self) -> None:
        win = Gtk.ApplicationWindow(application=self)
        win.add_css_class("mc-window")
        win.remove_css_class("background")
        win.set_decorated(False)
        win.set_resizable(False)
        if Gtk4LayerShell.is_supported():
            Gtk4LayerShell.init_for_window(win)
            Gtk4LayerShell.set_namespace(win, "superfluid-overlay")
            Gtk4LayerShell.set_layer(win, Gtk4LayerShell.Layer.OVERLAY)
            Gtk4LayerShell.set_keyboard_mode(win, Gtk4LayerShell.KeyboardMode.NONE)
            Gtk4LayerShell.set_exclusive_zone(win, -1)

        overlay = Gtk.Overlay()
        wrap = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        wrap.add_css_class("bubble-wrap")
        wrap.set_valign(Gtk.Align.CENTER)

        pill = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        pill.add_css_class("mc-tooltip")

        lbl = Gtk.Label(label="")
        lbl.add_css_class("mc-text")
        lbl.set_wrap(True)
        lbl.set_max_width_chars(46)
        lbl.set_xalign(0.5)
        pill.append(lbl)

        cube = Gtk.Box()
        cube.add_css_class("mc-cube")
        cube.set_valign(Gtk.Align.CENTER)

        wrap.append(pill)
        wrap.append(cube)
        overlay.set_child(wrap)

        close_btn = Gtk.Button(label="×")
        close_btn.add_css_class("mc-close")
        close_btn.set_halign(Gtk.Align.START)
        close_btn.set_valign(Gtk.Align.START)
        close_btn.set_margin_start(4)
        close_btn.set_margin_top(2)
        close_btn.connect("clicked", lambda *_: self.hide_bubble())
        overlay.add_overlay(close_btn)

        win.set_child(overlay)
        self.bubble_win = win
        self.pill_box = pill
        self.text_label = lbl
        self.cube = cube

    def _build_status_window(self) -> None:
        win = Gtk.ApplicationWindow(application=self)
        win.add_css_class("mc-window")
        win.remove_css_class("background")
        win.set_decorated(False)
        win.set_resizable(False)
        if Gtk4LayerShell.is_supported():
            Gtk4LayerShell.init_for_window(win)
            Gtk4LayerShell.set_namespace(win, "superfluid-status")
            Gtk4LayerShell.set_layer(win, Gtk4LayerShell.Layer.OVERLAY)
            Gtk4LayerShell.set_keyboard_mode(win, Gtk4LayerShell.KeyboardMode.NONE)
            Gtk4LayerShell.set_anchor(win, Gtk4LayerShell.Edge.TOP, True)
            Gtk4LayerShell.set_margin(win, Gtk4LayerShell.Edge.TOP, 48)
            Gtk4LayerShell.set_exclusive_zone(win, -1)

        wrap = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        wrap.add_css_class("status-wrap")

        pill = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        pill.add_css_class("mc-status-pill")

        lbl = Gtk.Label(label="Listening")
        led = Gtk.Box()
        led.add_css_class("mc-led")
        led.set_valign(Gtk.Align.CENTER)
        pill.append(lbl)
        pill.append(led)
        wrap.append(pill)
        win.set_child(wrap)

        self.status_win = win
        self.status_label = lbl
        self.status_led = led

    def _pulse_cube(self) -> bool:
        if self.cube is not None and self.bubble_win is not None and self.bubble_win.get_visible():
            self._pulse_dim = not self._pulse_dim
            if self._pulse_dim:
                self.cube.add_css_class("dim")
            else:
                self.cube.remove_css_class("dim")
        return True

    def show_status(self, text: str, thinking: bool = False) -> None:
        if self.status_win is None or self.status_label is None or self.status_led is None:
            return
        self.status_label.set_text(text)
        if thinking:
            self.status_led.add_css_class("thinking")
        else:
            self.status_led.remove_css_class("thinking")
        self.status_win.set_visible(True)
        self.status_win.present()

    def hide_status(self) -> None:
        if self.status_win is not None:
            self.status_win.set_visible(False)

    def show_bubble(self, text: str, ttl_ms: int = 8000) -> None:
        clean = " ".join(text.strip().split())
        if not clean or self.bubble_win is None or self.text_label is None or self.pill_box is None:
            return
        if self._type_source is not None:
            GLib.source_remove(self._type_source)
            self._type_source = None
        if self._hide_source is not None:
            GLib.source_remove(self._hide_source)
            self._hide_source = None

        if len(clean) > 42:
            self.pill_box.add_css_class("mc-tooltip-multiline")
        else:
            self.pill_box.remove_css_class("mc-tooltip-multiline")

        self._full_text = clean
        self._shown_chars = 0
        self.text_label.set_text("")
        self.bubble_win.set_visible(True)
        self.bubble_win.present()

        def step_type() -> bool:
            if self.text_label is None:
                return False
            self._shown_chars = min(len(self._full_text), self._shown_chars + 2)
            self.text_label.set_text(self._full_text[: self._shown_chars])
            if self._shown_chars >= len(self._full_text):
                self._type_source = None
                self._hide_source = GLib.timeout_add(ttl_ms, self._auto_hide)
                return False
            return True

        self._type_source = GLib.timeout_add(16, step_type)

    def _auto_hide(self) -> bool:
        self._hide_source = None
        self.hide_bubble()
        return False

    def hide_bubble(self) -> None:
        if self._type_source is not None:
            GLib.source_remove(self._type_source)
            self._type_source = None
        if self._hide_source is not None:
            GLib.source_remove(self._hide_source)
            self._hide_source = None
        if self.bubble_win is not None:
            self.bubble_win.set_visible(False)

    def _shutdown(self) -> bool:
        self._stop.set()
        self.quit()
        return False

    def _handle_action_cursor(self, ev: dict) -> None:
        act = ev.get("action")
        if not isinstance(act, dict):
            return
        kind = act.get("kind")
        if kind in ("click", "double_click", "right_click", "move"):
            x = act.get("x")
            y = act.get("y")
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                GLib.idle_add(
                    self.move_agent_cursor,
                    float(x) / 1000.0,
                    float(y) / 1000.0,
                    kind != "move",
                    2.0,
                    None,
                )
        elif kind == "drag":
            x1, y1 = act.get("x1"), act.get("y1")
            x2, y2 = act.get("x2"), act.get("y2")
            if all(isinstance(v, (int, float)) for v in (x1, y1, x2, y2)):
                GLib.idle_add(
                    self.move_agent_cursor,
                    float(x2) / 1000.0,
                    float(y2) / 1000.0,
                    True,
                    2.2,
                    (float(x1) / 1000.0, float(y1) / 1000.0),
                )

    def _poll_loop(self) -> None:
        cursor = 0
        session = None
        while not self._stop.is_set():
            try:
                if session is None:
                    with urllib.request.urlopen(f"{self.server}/config", timeout=2) as r:
                        cfg = json.loads(r.read().decode())
                    session = cfg.get("session")
                    cursor = 0
                with urllib.request.urlopen(f"{self.server}/events/{cursor}", timeout=3) as r:
                    batch = json.loads(r.read().decode())
                cursor = batch.get("next", cursor)
                for ev in batch.get("events", []):
                    et = ev.get("event")
                    if et == "OVERLAY_STATUS":
                        st = str(ev.get("status") or "").strip()
                        thinking = bool(ev.get("thinking", False))
                        if st:
                            if not thinking:
                                self._mic_active = True
                            GLib.idle_add(self.show_status, st, thinking)
                        else:
                            self._mic_active = False
                            GLib.idle_add(self.hide_status)
                    elif et == "OVERLAY_SAY":
                        txt = str(ev.get("text") or "").strip()
                        ttl = int(ev.get("ttl_ms") or 8000)
                        if txt:
                            GLib.idle_add(self.show_bubble, txt, ttl)
                            if self._mic_active:
                                GLib.idle_add(self.show_status, "Listening", False)
                            else:
                                GLib.idle_add(self.hide_status)
                    elif et == "SERVER_SEND":
                        self._handle_action_cursor(ev)
                    elif et == "VLM_RESPONSE":
                        say = ev.get("say")
                        if isinstance(say, list) and say:
                            txt = " · ".join(str(x) for x in say if x)
                            if txt:
                                GLib.idle_add(self.show_bubble, txt, 8500)
                        GLib.idle_add(self.set_agent_cursor_active, False)
                        if self._mic_active:
                            GLib.idle_add(self.show_status, "Listening", False)
                        else:
                            GLib.idle_add(self.hide_status)
                    elif et == "DECISION_START":
                        if ev.get("prompt"):
                            GLib.idle_add(self.show_status, "Thinking", True)
                            GLib.idle_add(self.set_agent_cursor_active, True)
                    elif et == "PREEMPT":
                        GLib.idle_add(self.set_agent_cursor_active, False)
                        GLib.idle_add(self.show_status, "Listening", False)
                    elif et == "STT_RESULT":
                        if ev.get("live"):
                            self._mic_active = True
                            GLib.idle_add(self.show_status, "Listening", False)
            except Exception:
                session = None
                time.sleep(0.6)
                continue
            time.sleep(0.08)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Minecraft-inspired voxel Wayland overlay HUD + diamond pixel cursor for Superfluid."
    )
    ap.add_argument("--server", default="http://127.0.0.1:8787")
    ap.add_argument("--demo-text", default=None, help="Show a demo tooltip directly without server.")
    ap.add_argument("--demo-cursor", action="store_true", help="Show the diamond pixel active cursor.")
    ap.add_argument("--demo-seconds", type=float, default=3.0)
    args = ap.parse_args()

    app = SuperfluidOverlay(
        args.server,
        demo_text=args.demo_text,
        demo_seconds=args.demo_seconds,
        demo_cursor=args.demo_cursor,
    )
    app.run(None)


if __name__ == "__main__":
    main()
