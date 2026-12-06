"""Fixed-screen terminal menus with a line-mode fallback."""

import getpass
import re
import sys

ESCAPES = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
SECTIONS = ("Select", "Plan", "Setup", "Run", "Results")


def format_estimate(seconds):
    """Round wall-clock estimates for display after summing the selected stages."""
    hours = seconds / 3600
    if hours < 1:
        return "<1 h"
    step = 10 if hours >= 100 else 1
    return f"~{int(hours / step + 0.5) * step} h"


class LineUI:
    poll_interval = 15

    def section(self, title):
        if title == "Select":
            self.say("N4LA Artifact Runner")

    def say(self, line):
        print(line, flush=True)

    def error(self, line):
        print(line, file=sys.stderr, flush=True)

    def refresh(self):
        pass

    def begin_job(self):
        pass

    def ask(self, prompt, default=""):
        value = input(f"{prompt}{f' [{default}]' if default else ''}: ").strip()
        return value or default

    def secret(self, prompt):
        return getpass.getpass(prompt).strip()

    def choose(self, prompt, items, *, multiple=False, default=""):
        for index, item in enumerate(items, 1):
            self.say(f"  {index}. {item}")
        if multiple:
            self.say("Enter comma-separated numbers or all.")
        while True:
            value = self.ask(prompt, default)
            if value.lower() == "q":
                raise KeyboardInterrupt
            try:
                numbers = (
                    list(range(1, len(items) + 1))
                    if multiple and value.lower() == "all"
                    else sorted({int(part) for part in value.split(",")})
                )
                if (multiple or len(numbers) == 1) and all(
                    1 <= number <= len(items) for number in numbers
                ):
                    return numbers
            except ValueError:
                pass
            self.say("Enter listed numbers, or q to quit.")

    def review(self):
        pass

    def child_line(self, line):
        if line.startswith(
            ("RUN ", "Preparing", "ERROR", "Figure", "Running ", "All five")
        ):
            self.say(line)

    def progress(self, report, job, elapsed):
        pass

    def finish(self):
        pass


class TerminalUI:
    poll_interval = 0.25

    def __init__(self, screen, curses, title="Artifact Runner"):
        self.screen = screen
        self.curses = curses
        self.title = title
        self.current = "Select"
        self.lines = []
        self.tail = []
        self.theme = {
            "banner": curses.A_BOLD,
            "active": curses.A_REVERSE,
            "dim": curses.A_DIM,
        }
        if curses.has_colors():
            try:
                curses.start_color()
                curses.use_default_colors()
                curses.init_pair(1, curses.COLOR_CYAN, -1)
                curses.init_pair(2, curses.COLOR_BLACK, curses.COLOR_CYAN)
                self.theme.update(
                    banner=curses.color_pair(1) | curses.A_BOLD,
                    active=curses.color_pair(2) | curses.A_BOLD,
                )
            except curses.error:
                pass
        self.cursor(False)

    @property
    def capacity(self):
        return max(1, self.screen.getmaxyx()[0] - 6)

    def cursor(self, visible):
        try:
            self.curses.curs_set(int(visible))
        except self.curses.error:
            pass

    def put(self, y, x, text, style=0):
        height, width = self.screen.getmaxyx()
        if y < height and x < width - 1:
            try:
                self.screen.addnstr(y, x, text, width - x - 1, style)
            except self.curses.error:
                pass

    def draw(self, rows, footer, *, scroll=0, active=None, column_offset=0):
        height, width = self.screen.getmaxyx()
        self.screen.erase()
        self.put(0, 2, f"N4LA  /  {self.title}", self.theme["banner"])
        column = 2
        for step in SECTIONS:
            label = f" {step} "
            self.put(
                2,
                column,
                label,
                self.theme["active"] if step == self.current else self.theme["dim"],
            )
            column += len(label) + 1
        self.put(3, 2, "─" * max(0, width - 4), self.theme["dim"])
        if height < 12 or width < 44:
            self.put(4, 2, "Enlarge the terminal to use this screen.")
        else:
            for y, text in enumerate(rows[scroll : scroll + self.capacity], 4):
                index = y - 4 + scroll
                self.put(
                    y,
                    2,
                    text[column_offset:],
                    self.theme["active"] if index == active else 0,
                )
        self.put(height - 2, 2, "─" * max(0, width - 4), self.theme["dim"])
        self.put(height - 1, 2, footer, self.theme["dim"])
        self.screen.refresh()

    def section(self, title):
        self.current = title
        self.lines = []
        if title == "Run":
            self.tail = []
        self.draw([], "Ctrl+C exits")

    def say(self, line):
        self.lines.extend(str(line).splitlines() or [""])

    def error(self, line):
        self.say(line)

    def refresh(self):
        self.draw(
            self.lines, "Ctrl+C exits", scroll=max(0, len(self.lines) - self.capacity)
        )

    def begin_job(self):
        self.tail = []

    def ask(self, prompt, default=""):
        return self.field(prompt, default)

    def secret(self, prompt):
        return self.field(prompt, "", hidden=True)

    def field(self, prompt, default, *, hidden=False):
        value = []
        offset = 0
        while True:
            shown = ["•"] * len(value) if hidden else value.copy()
            shown.insert(offset, "▏")
            suffix = f"  [default: {default}]" if default else ""
            width = max(10, self.screen.getmaxyx()[1] - 5)
            text = "".join(shown)
            start = max(0, offset - width + 4)
            rows = [
                *self.lines[-max(0, self.capacity - 3) :],
                "",
                prompt.rstrip(":") + suffix,
                text[start:],
            ]
            self.draw(
                rows,
                "Enter  Accept    Esc  Cancel",
                scroll=max(0, len(rows) - self.capacity),
            )
            key = self.screen.get_wch()
            if key in ("\n", "\r", self.curses.KEY_ENTER):
                return "".join(value).strip() or default
            if key in ("\x1b", "\x03"):
                raise KeyboardInterrupt
            if key in ("\b", "\x7f", self.curses.KEY_BACKSPACE):
                if offset:
                    del value[offset - 1]
                    offset -= 1
            elif key == self.curses.KEY_DC and offset < len(value):
                del value[offset]
            elif key == self.curses.KEY_LEFT:
                offset = max(0, offset - 1)
            elif key == self.curses.KEY_RIGHT:
                offset = min(len(value), offset + 1)
            elif key in (self.curses.KEY_HOME, "\x01"):
                offset = 0
            elif key in (self.curses.KEY_END, "\x05"):
                offset = len(value)
            elif key == "\x15":
                value.clear()
                offset = 0
            elif isinstance(key, str) and key.isprintable():
                value.insert(offset, key)
                offset += 1

    def choose(self, prompt, items, *, multiple=False, default=""):
        items = list(items)
        selected = set(range(len(items))) if default == "all" else set()
        cursor = int(default) - 1 if default.isdigit() else 0
        notice = ""
        while True:
            rows = [prompt, ""]
            for i, label in enumerate(items):
                mark = ("[x]" if i in selected else "[ ]") + " " if multiple else ""
                prefix = "› " if cursor == i else "  "
                rows.append(prefix + mark + label)
            if notice:
                rows.extend(["", notice])
            footer = (
                "↑/↓ Move    Space Toggle    A All    Enter Confirm    Esc Cancel"
                if multiple
                else "↑/↓ Move    Enter Select    Esc Cancel"
            )
            active = cursor + 2
            self.draw(
                rows, footer, scroll=max(0, active - self.capacity + 1), active=active
            )
            key = self.screen.get_wch()
            if key in ("\x1b", "\x03", "q"):
                raise KeyboardInterrupt
            if key in (self.curses.KEY_UP, "k"):
                cursor = (cursor - 1) % len(items)
            elif key in (self.curses.KEY_DOWN, "j"):
                cursor = (cursor + 1) % len(items)
            elif key == " " and multiple:
                selected.symmetric_difference_update({cursor})
            elif key in ("a", "A") and multiple:
                selected = (
                    set() if len(selected) == len(items) else set(range(len(items)))
                )
            elif key in ("\n", "\r", self.curses.KEY_ENTER):
                if not multiple:
                    return [cursor + 1]
                if selected:
                    return sorted(i + 1 for i in selected)
                notice = "Select at least one item."

    def document(self, footer, *, cancel=False):
        scroll = column = 0
        while True:
            limit = max(0, len(self.lines) - self.capacity)
            right = max(
                0, max(map(len, self.lines), default=0) - self.screen.getmaxyx()[1] + 3
            )
            scroll, column = min(scroll, limit), min(column, right)
            self.draw(self.lines, footer, scroll=scroll, column_offset=column)
            key = self.screen.get_wch()
            if key in ("\n", "\r", self.curses.KEY_ENTER):
                return
            if key in ("\x1b", "\x03", "q"):
                if cancel:
                    raise KeyboardInterrupt
                return
            if key == self.curses.KEY_RIGHT:
                column = min(right, column + 8)
            elif key == self.curses.KEY_LEFT:
                column = max(0, column - 8)
            elif key in (self.curses.KEY_DOWN, "j", self.curses.KEY_NPAGE):
                scroll = min(
                    limit,
                    scroll + (self.capacity if key == self.curses.KEY_NPAGE else 1),
                )
            elif key in (self.curses.KEY_UP, "k", self.curses.KEY_PPAGE):
                scroll = max(
                    0, scroll - (self.capacity if key == self.curses.KEY_PPAGE else 1)
                )
            elif key == self.curses.KEY_HOME:
                scroll = 0
            elif key == self.curses.KEY_END:
                scroll = limit

    def review(self):
        self.document(
            "Arrows Scroll    PgUp/PgDn Page    Enter Continue    Esc Cancel",
            cancel=True,
        )

    def child_line(self, line):
        self.tail.append(ESCAPES.sub("", line).replace("\t", " ").strip("\r"))
        self.tail = self.tail[-80:]

    def progress(self, report, job, elapsed):
        completed = sum(j["status"] == "complete" for j in report["jobs"])
        total = len(report["jobs"])
        filled = 24 * completed // total
        estimate = report["estimated_seconds"]
        plan = f"   Plan {format_estimate(estimate)}" if estimate is not None else ""
        rows = [
            f"Jobs complete  {completed}/{total}  [{'#' * filled + '-' * (24 - filled)}]",
            job["label"],
            *(
                ["Stage: " + job["data"]["native_status"]]
                if job["data"].get("native_status")
                else []
            ),
            f"Current job {int(elapsed) // 60:d}m {int(elapsed) % 60:02d}s{plan}",
            report.get("report_path") or f"{report['work_dir']}/run.json",
            "",
            "Recent runner output",
        ]
        if self.tail:
            rows.extend(self.tail[-max(1, self.capacity - len(rows)) :])
        else:
            rows.append("Waiting for runner output…")
        self.draw(rows, "Ctrl+C or Esc  Stop and save results")
        self.screen.timeout(0)
        try:
            if self.screen.get_wch() in ("\x1b", "\x03", "q"):
                raise KeyboardInterrupt
        except self.curses.error:
            pass
        finally:
            self.screen.timeout(-1)

    def finish(self):
        self.document("Arrows Scroll    PgUp/PgDn Page    Enter or Q  Close")
