"""Buttons that change their face while Shift is held."""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))

from gui_harness import load_isolated

M = load_isolated("shift_buttons")


class _Size:
    """The part of QSize the module uses."""

    def __init__(self, width):
        self._width = width

    def width(self):
        return self._width

    def expandedTo(self, other):
        return _Size(max(self._width, other.width()))


class _Button:
    """A button whose hint grows with its text, as a real one does."""

    def __init__(self, text, enabled=True):
        self._text, self._icon, self._tip, self._on = text, "icon", "tip", enabled
        self.minimum = 0
        self.clicked = MagicMock()

    def ensurePolished(self):
        pass

    def sizeHint(self):
        return _Size(10 * len(self._text))

    def setMinimumWidth(self, width):
        self.minimum = width

    def text(self):
        return self._text

    def icon(self):
        return self._icon

    def toolTip(self):
        return self._tip

    def isEnabled(self):
        return self._on

    def setText(self, text):
        self._text = text

    def setIcon(self, icon):
        self._icon = icon

    def setToolTip(self, tip):
        self._tip = tip

    def setEnabled(self, enabled):
        self._on = enabled

    def face(self):
        return self._text, self._icon, self._tip, self._on


class TestShiftButtons(unittest.TestCase):
    PLAIN = ("MO", "icon", "tip", True)
    OTHER = ("Density", "density icon", "", True)

    def setUp(self):
        self.held = False
        app = MagicMock()
        app.queryKeyboardModifiers.return_value.__and__ = lambda *_: int(self.held)
        patcher = patch.object(M, "QApplication", app)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.window = MagicMock()
        self.buttons = M.ShiftButtons(self.window)
        self.button = _Button("MO")
        self.plain, self.shifted = MagicMock(), MagicMock()
        self.buttons.add(
            self.button, self.plain, "Density", "density icon", self.shifted
        )
        self.buttons.set_other(self.button, True, "needs coefficients")

    def _send(self, kind, key=None):
        event = MagicMock()
        event.type.return_value = getattr(M.QEvent.Type, kind)
        event.key.return_value = key
        self.assertIs(self.buttons.eventFilter(self.window, event), False)

    def test_it_watches_its_own_window_only(self):
        self.window.installEventFilter.assert_called_once_with(self.buttons)

    def test_adding_keeps_the_face_and_reserves_the_wider_text(self):
        self.assertEqual(self.button.face(), self.PLAIN)
        self.assertEqual(self.button.minimum, 70)

    def test_the_face_follows_the_shift_key(self):
        for _ in range(2):  # auto-repeat
            self._send("KeyPress", M.Qt.Key.Key_Shift)
            self.assertEqual(self.button.face(), self.OTHER)
        self._send("KeyRelease", M.Qt.Key.Key_Shift)
        self.assertEqual(self.button.face(), self.PLAIN)

    def test_another_key_changes_nothing(self):
        self._send("KeyPress", M.Qt.Key.Key_A)
        self.assertEqual(self.button.face(), self.PLAIN)

    def test_the_face_does_not_stick_when_the_window_is_left(self):
        self._send("KeyPress", M.Qt.Key.Key_Shift)
        self._send("WindowDeactivate")
        self.assertEqual(self.button.face(), self.PLAIN)

    def test_returning_with_shift_down_shows_the_second_face(self):
        self.held = True
        self._send("WindowActivate")
        self.assertEqual(self.button.face(), self.OTHER)

    def test_the_focus_returns_to_the_button_that_shift_disabled(self):
        before, after = MagicMock(), MagicMock()
        self.window.focusWidget.side_effect = [before, after]
        self.buttons.set_shifted(True)
        self.window.focusWidget.side_effect = [after, after]
        self.buttons.set_shifted(False)
        before.setFocus.assert_called_once_with()

    def test_a_focus_moved_with_shift_tab_stays(self):
        before, after, chosen = MagicMock(), MagicMock(), MagicMock()
        self.window.focusWidget.side_effect = [before, after]
        self.buttons.set_shifted(True)
        self.window.focusWidget.side_effect = [chosen, chosen]
        self.buttons.set_shifted(False)
        before.setFocus.assert_not_called()

    def test_a_missing_result_disables_the_second_face_with_the_reason(self):
        self.buttons.set_other(self.button, None, "needs coefficients")
        self.buttons.set_shifted(True)
        self.assertEqual(
            self.button.face(), ("Density", "density icon", "needs coefficients", False)
        )
        self.buttons.set_shifted(False)
        self.assertEqual(self.button.face(), self.PLAIN)

    def test_a_click_runs_the_action_of_the_face_shown(self):
        click = self.button.clicked.connect.call_args.args[0]
        click()
        self.assertEqual((self.plain.call_count, self.shifted.call_count), (1, 0))
        self._send("KeyPress", M.Qt.Key.Key_Shift)
        click()
        self.assertEqual((self.plain.call_count, self.shifted.call_count), (1, 1))


if __name__ == "__main__":
    unittest.main()
