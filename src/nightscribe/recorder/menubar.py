"""메뉴 막대에 녹음 상태를 항상 보여 주고, 일시정지와 헤드폰 경고를 맡아요."""

import signal
import subprocess
from datetime import datetime
from pathlib import Path

import objc
from AppKit import (
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSMenu,
    NSMenuItem,
    NSStatusBar,
    NSVariableStatusItemLength,
    NSWorkspace,
)
from Foundation import (
    NSURL,
    NSObject,
    NSProcessInfo,
    NSRunLoop,
    NSRunLoopCommonModes,
    NSTimer,
)

from . import mac
from .service import Recorder, Status, Surroundings, open_microphone

TITLES = {
    Status.LISTENING: "🎙 듣는 중",
    Status.SAVING: "🔴 저장 중",
    Status.PAUSED: "⏸ 일시정지",
    Status.OFF_HOURS: "🌙 근무 외",
    Status.LOCKED: "🔒 멈춤",
    Status.PROBLEM: "⚠️ 녹음 안 됨",
}
ACTIVE = {Status.LISTENING, Status.SAVING, Status.PROBLEM}

_KEEP_APP_AWAKE = 0x00FFFFFF & ~(1 << 20)  # NSActivityUserInitiatedAllowingIdleSystemSleep
_KEEP_DISPLAY_AWAKE = 1 << 40  # NSActivityIdleDisplaySleepDisabled


class MenuBar(NSObject):
    def initWithHome_(self, home: Path):
        self = objc.super(MenuBar, self).init()
        if self is None:
            return None
        self.recorder = Recorder(home, open_microphone)
        self.headphones = []
        self.warned = set()
        self.last_problem = None
        self.display_activity = None
        self.app_activity = NSProcessInfo.processInfo().beginActivityWithOptions_reason_(
            _KEEP_APP_AWAKE, "근무 시간 녹음"
        )
        return self

    def applicationDidFinishLaunching_(self, _notification):
        self.item = NSStatusBar.systemStatusBar().statusItemWithLength_(NSVariableStatusItemLength)
        menu = NSMenu.alloc().init()
        menu.setAutoenablesItems_(False)
        self.status_line = self._add(menu, "", None)
        self.problem_line = self._add(menu, "", None)
        self.config_line = self._add(menu, "", None)
        self.headphone_line = self._add(menu, "", None)
        self.exception_line = self._add(menu, "", "ignoreHeadphones:")
        menu.addItem_(NSMenuItem.separatorItem())
        self.pause_line = self._add(menu, "", "togglePause:")
        self.discard_line = self._add(menu, "저장 중인 대화를 지우고 일시정지", "discard:")
        menu.addItem_(NSMenuItem.separatorItem())
        self._add(menu, "녹음 폴더 열기", "openRecordings:")
        self._add(menu, "설정 파일 열기", "openConfig:")
        self._add(menu, "종료", "quit:")
        self.item.setMenu_(menu)

        self.has_key = mac.register_pause_key(self._toggle_pause)
        # 메뉴를 펼쳐 둔 동안에도 화면 잠금을 확인하도록 common 모드에 넣어요.
        timer = NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            1.0, self, "tick:", None, True
        )
        NSRunLoop.currentRunLoop().addTimer_forMode_(timer, NSRunLoopCommonModes)
        self.tick_(None)

    def applicationWillTerminate_(self, _notification):
        self.recorder.close()

    def tick_(self, _timer):
        around = Surroundings(
            now=datetime.now().astimezone(),
            locked=mac.screen_locked(),
            input_device=mac.default_input_device(),
        )
        status = self.recorder.update(around)
        self._check_headphones(status)
        self._keep_display_awake(status in ACTIVE)
        self._announce_problem()
        self._show(status)

    # --- 메뉴 동작 ---

    def togglePause_(self, _sender):
        self._toggle_pause()

    def discard_(self, _sender):
        self.recorder.pause(datetime.now(), discard=True)
        self.tick_(None)

    def ignoreHeadphones_(self, _sender):
        self.recorder.state.not_headphones += [device.uid for device in self.headphones]
        self.recorder.state.save()
        self.tick_(None)

    def openRecordings_(self, _sender):
        NSWorkspace.sharedWorkspace().openURL_(NSURL.fileURLWithPath_(str(self.recorder.recordings)))

    def openConfig_(self, _sender):
        subprocess.Popen(["/usr/bin/open", "-t", str(self.recorder.config_path)])

    def quit_(self, _sender):
        NSApplication.sharedApplication().terminate_(None)

    @objc.python_method
    def _toggle_pause(self):
        if self.recorder.status is Status.PAUSED:
            self.recorder.resume()
        else:
            self.recorder.pause(datetime.now())
        self.tick_(None)

    # --- 표시 ---

    @objc.python_method
    def _add(self, menu, title, action):
        item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, "")
        item.setTarget_(self)
        item.setEnabled_(action is not None)
        menu.addItem_(item)
        return item

    @objc.python_method
    def _check_headphones(self, status):
        ignored = self.recorder.state.not_headphones
        self.headphones = [
            device
            for device in mac.output_devices()
            if mac.is_headphones(device) and device.uid not in ignored
        ]
        connected = {device.uid for device in self.headphones}
        self.warned &= connected
        # 근무 시간이 아닐 때 연결한 헤드폰은 녹음을 시작할 때 알려요.
        if status in ACTIVE and connected - self.warned:
            self.warned = connected
            notify("헤드폰이 연결되어 있어요", "상대의 말이 녹음되지 않아요. 헤드폰 연결을 해제해 주세요.")

    @objc.python_method
    def _keep_display_awake(self, active):
        """화면이 저절로 꺼지면 녹음도 멈춰서, 녹음해야 하는 동안에는 켜 둬요.

        마이크에 잠깐 문제가 생겨도 유지해요. 그때 화면이 꺼지면 다시 녹음하지 못해요.
        """
        info = NSProcessInfo.processInfo()
        if active and self.display_activity is None:
            self.display_activity = info.beginActivityWithOptions_reason_(
                _KEEP_DISPLAY_AWAKE, "근무 시간 녹음"
            )
        elif not active and self.display_activity is not None:
            info.endActivity_(self.display_activity)
            self.display_activity = None

    @objc.python_method
    def _announce_problem(self):
        problem = self.recorder.problem
        if problem and problem != self.last_problem:
            notify("녹음하지 못하고 있어요", problem)
        self.last_problem = problem

    @objc.python_method
    def _show(self, status):
        title = TITLES[status]
        if self.headphones:
            title += " · ⚠️ 헤드폰"
        self.item.button().setTitle_(title)
        self.status_line.setTitle_(status.value)

        names = ", ".join(device.name for device in self.headphones)
        _show_line(self.problem_line, self.recorder.problem)
        _show_line(self.config_line, self.recorder.config_error)
        _show_line(self.headphone_line, names and f"⚠️ 헤드폰: {names}. 상대의 말이 녹음되지 않아요")
        _show_line(self.exception_line, names and "헤드폰이 아니에요 (다시 경고하지 않기)")

        key = " (⌃⌥⌘P)" if self.has_key else ""
        label = "다시 녹음하기" if status is Status.PAUSED else "오늘은 일시정지"
        self.pause_line.setTitle_(label + key)
        self.discard_line.setHidden_(status is not Status.SAVING)


def _show_line(item, text):
    item.setTitle_(text or "")
    item.setHidden_(not text)


def notify(title: str, message: str) -> None:
    """알림이 꺼져 있을 수 있어서, 같은 내용을 메뉴 막대에도 항상 남겨요."""
    script = "on run argv\ndisplay notification (item 2 of argv) with title (item 1 of argv)\nend run"
    subprocess.Popen(
        ["/usr/bin/osascript", "-e", script, title, message],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def run(home: Path) -> None:
    application = NSApplication.sharedApplication()
    application.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    menu_bar = MenuBar.alloc().initWithHome_(home)
    application.setDelegate_(menu_bar)
    # 파이썬 신호 처리는 타이머가 도는 1초 안에 실행돼요.
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: application.terminate_(None))
    application.run()
