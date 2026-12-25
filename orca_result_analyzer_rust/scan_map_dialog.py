"""Graph settings of the trajectory window, and the plane its scan map shows."""

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .scan_map import (
    CHOICES,
    DEFAULT_OPTIONS,
    LIMITS,
    ScanPlane,
    coordinate_labels,
    map_planes,
)


class PlaneSelector(QWidget):
    """Chooses the map of a scan over more than two coordinates."""

    def __init__(self, steps, on_change):
        super().__init__()
        self._steps = steps
        self._on_change = on_change
        self._pairs = map_planes(steps)
        self.plane = ScanPlane(steps, self._pairs[0])
        self._labels = coordinate_labels(steps, self.plane.count)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Map over:"))
        self.combo_pair = QComboBox()
        for x, y in self._pairs:
            self.combo_pair.addItem(f"{self._labels[x]}, {self._labels[y]}")
        self.combo_pair.currentIndexChanged.connect(self.on_pair_changed)
        layout.addWidget(self.combo_pair)
        self._held = []  # (label, combo) of each coordinate held at a value
        for _k in self.plane.held:
            label, combo = QLabel(""), QComboBox()
            combo.currentIndexChanged.connect(self.on_held_changed)
            layout.addWidget(label)
            layout.addWidget(combo)
            self._held.append((label, combo))
        layout.addStretch()
        self._show_held()

    def _show_held(self):
        """List the values of the held coordinates, the current ones selected."""
        for (label, combo), (k, n) in zip(self._held, self.plane.held.items()):
            label.setText(f"at {self._labels[k]} =")
            combo.blockSignals(True)
            combo.clear()
            combo.addItems([f"{value:g}" for value in self.plane.lines[k]])
            combo.setCurrentIndex(n)
            combo.blockSignals(False)

    def follow(self, step):
        """Move to the plane of *step*; True if that is another one."""
        if not self.plane.follow(step):
            return False
        self._show_held()
        return True

    def on_pair_changed(self, _index=None):
        """Map over the chosen two coordinates."""
        pair = self._pairs[self.combo_pair.currentIndex()]
        self.plane = ScanPlane(self._steps, pair)
        self._show_held()
        self._on_change(True)

    def on_held_changed(self, _index=None):
        """Hold the other coordinates at the chosen values."""
        for (_label, combo), k in zip(self._held, self.plane.held):
            self.plane.held[k] = combo.currentIndex()
        self._on_change(False)


class GraphSettingsDialog(QDialog):
    """Edits the graph options; every change is applied to the plot at once."""

    def __init__(self, parent, options, on_change, controls=()):
        """*controls* are the window's own (label, widgets) rows, shown first."""
        super().__init__(parent)
        self.setWindowTitle("Graph Settings")
        self._on_change = on_change
        self._loading = True
        self._widgets = {}

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        for label, widgets in controls:
            row = QHBoxLayout()
            for widget in widgets:
                row.addWidget(widget)
            row.addStretch()
            form.addRow(label, row)
        self._add_text(form, "title", "Title:")
        self._add_text(form, "xlabel", "X label:")
        self._add_text(form, "ylabel", "Y label:")
        self._add_number(form, "font_size", "Font size:", QSpinBox())
        self._add_number(form, "marker_size", "Marker size:", QSpinBox())
        self._add_check(form, "points", "Calculated points")
        self._add_check(form, "lines", "Lines")
        self._add_check(form, "limit_energy", "Limit the energy range")
        energy = QDoubleSpinBox()
        energy.setDecimals(4)
        energy.setToolTip("Above the lowest point, in the unit shown on the plot")
        self._add_number(form, "max_energy", "Highest energy:", energy)

        self.profile_group = QGroupBox("Energy profile")
        form = QFormLayout(self.profile_group)
        self._add_choice(form, "line_color", "Line color:")
        width = QDoubleSpinBox()
        width.setSingleStep(0.5)
        self._add_number(form, "line_width", "Line width:", width)
        self._add_choice(form, "point_color", "Point color:")
        self._add_check(form, "grid", "Grid")
        layout.addWidget(self.profile_group)

        self.map_group = QGroupBox("2D map")
        form = QFormLayout(self.map_group)
        self._add_choice(form, "colormap", "Color map:")
        self._add_number(form, "levels", "Contour levels:", QSpinBox())
        self._add_check(form, "fill", "Fill between contours")
        self._add_check(form, "line_labels", "Energies on the lines")
        self._add_check(form, "swap_axes", "Swap X and Y")
        layout.addWidget(self.map_group)

        buttons = QHBoxLayout()
        reset = QPushButton("Reset")
        reset.clicked.connect(self.reset)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        for button in (reset, close):
            button.setAutoDefault(False)  # Enter in a field would press it
        buttons.addWidget(reset)
        buttons.addStretch()
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.set_options(options)

    def show_map_options(self, is_map):
        """Show the settings of the 2D map or those of the energy profile."""
        self.map_group.setVisible(is_map)
        self.profile_group.setVisible(not is_map)

    def _add_text(self, form, key, label):
        """Add a line edit; left empty, the plot keeps its automatic text."""
        edit = QLineEdit()
        edit.setPlaceholderText("Automatic")
        edit.textChanged.connect(self._changed)
        self._widgets[key] = edit
        form.addRow(label, edit)

    def _add_choice(self, form, key, label):
        """Add a combo box of the option's choices."""
        combo = QComboBox()
        combo.addItems(list(CHOICES[key]))
        combo.currentTextChanged.connect(self._changed)
        self._widgets[key] = combo
        form.addRow(label, combo)

    def _add_number(self, form, key, label, spin):
        """Add a spin box with its range."""
        spin.setRange(*LIMITS[key])
        spin.valueChanged.connect(self._changed)
        self._widgets[key] = spin
        form.addRow(label, spin)

    def _add_check(self, form, key, label):
        """Add a check box."""
        check = QCheckBox(label)
        check.toggled.connect(self._changed)
        self._widgets[key] = check
        form.addRow(check)

    def set_options(self, options):
        """Show *options* in the widgets without applying them."""
        self._loading = True
        for key, widget in self._widgets.items():
            value = options[key]
            if isinstance(value, bool):
                widget.setChecked(value)
            elif key in CHOICES:
                widget.setCurrentText(value)
            elif isinstance(value, str):
                widget.setText(value)
            else:
                widget.setValue(value)
        self._loading = False

    def options(self):
        """The options the widgets show."""
        values = {}
        for key, widget in self._widgets.items():
            default = DEFAULT_OPTIONS[key]
            if isinstance(default, bool):
                values[key] = widget.isChecked()
            elif key in CHOICES:
                values[key] = widget.currentText()
            elif isinstance(default, str):
                values[key] = widget.text().strip()
            else:
                values[key] = widget.value()
        return values

    def reset(self):
        """Return every shown option to its default and apply that."""
        self.set_options(DEFAULT_OPTIONS)
        self._changed()

    def _changed(self, _value=None):
        """Hand the current options to the plot."""
        if not self._loading:
            self._on_change(self.options())
