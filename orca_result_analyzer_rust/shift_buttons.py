"""Buttons that open a second window with Shift, and show which while it is held."""

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QApplication


class ShiftButtons(QObject):
    """Gives buttons of *window* a second face and action for the Shift key."""

    def __init__(self, window):
        super().__init__(window)
        self.shifted = False
        self._other = {}
        self._window = window
        self._moved_focus = None
        window.installEventFilter(self)

    def add(self, button, action, text, icon, shift_action):
        """Connect both actions of *button* and reserve the width of the wider face."""
        button.ensurePolished()
        hint = button.sizeHint()
        self._other[button] = (text, icon, "", False)
        self._swap(button)
        button.setMinimumWidth(hint.expandedTo(button.sizeHint()).width())
        self._swap(button)
        button.clicked.connect(lambda: self._click(action, shift_action))

    def set_other(self, button, enabled, missing=""):
        """Set whether *button* works with Shift, and the tooltip when it does not."""
        self.set_shifted(False)
        text, icon, _tooltip, _enabled = self._other[button]
        self._other[button] = (text, icon, "" if enabled else missing, bool(enabled))

    def set_shifted(self, shifted):
        """Show the second faces, or the normal ones."""
        if shifted == self.shifted:
            return
        self.shifted = shifted
        focused = self._window.focusWidget()
        for button in self._other:
            self._swap(button)
        now = self._window.focusWidget()
        if shifted:
            # Qt moves the focus off a button that gets disabled.
            self._moved_focus = (focused, now) if focused != now else None
        elif self._moved_focus and self._moved_focus[1] == now:
            self._moved_focus[0].setFocus()

    def eventFilter(self, _window, event):
        """Follow the Shift key while the window is active; consume nothing."""
        kind = event.type()
        if kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            if event.key() == Qt.Key.Key_Shift:
                self.set_shifted(kind == QEvent.Type.KeyPress)
        elif kind == QEvent.Type.WindowActivate:
            self.set_shifted(self._shift_held())
        elif kind == QEvent.Type.WindowDeactivate:
            self.set_shifted(False)
        return False

    @staticmethod
    def _shift_held():
        """Whether Shift is down now, even if another window saw the key change."""
        held = QApplication.queryKeyboardModifiers()
        return bool(held & Qt.KeyboardModifier.ShiftModifier)

    def _click(self, action, shift_action):
        """Run the action of the face shown."""
        if self.shifted:
            shift_action()
        else:
            action()

    def _swap(self, button):
        """Exchange the face shown with the stored one."""
        now = (button.text(), button.icon(), button.toolTip(), button.isEnabled())
        text, icon, tooltip, enabled = self._other[button]
        self._other[button] = now
        button.setText(text)
        button.setIcon(icon)
        button.setToolTip(tooltip)
        button.setEnabled(enabled)
