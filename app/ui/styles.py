DARK_STYLESHEET = """
/* ===== Base & Typography ===== */
QWidget {
    background-color: #16191E;
    color: #E2E8F0;
    font-family: "Segoe UI", "Inter", system-ui, sans-serif;
    font-size: 13px;
}

QMainWindow::separator {
    background-color: #0D0F12;
    width: 2px;
    height: 2px;
}

/* ===== Top Menu Bar & Toolbars ===== */
QMenuBar {
    background-color: #111318;
    border-bottom: 1px solid #21262E;
    padding: 2px 6px;
}
QMenuBar::item {
    padding: 5px 10px;
    border-radius: 5px;
}
QMenuBar::item:selected {
    background-color: #21262E;
}

QMenu {
    background-color: #1B1F26;
    border: 1px solid #2D333F;
    border-radius: 8px;
    padding: 4px;
}
QMenu::item {
    padding: 6px 24px 6px 12px;
    border-radius: 5px;
}
QMenu::item:selected {
    background-color: #3B82F6;
    color: #FFFFFF;
}
QMenu::separator {
    height: 1px;
    background-color: #2B313C;
    margin: 4px 8px;
}

QToolBar {
    background-color: #16191E;
    border: none;
    border-bottom: 1px solid #21262E;
    spacing: 5px;
    padding: 4px 8px;
}
QToolBar#leftToolRail {
    border-bottom: none;
    border-right: 1px solid #21262E;
    padding: 6px 4px;
    spacing: 3px;
}
QToolBar#optionsBar {
    background-color: #1A1E25;
    border-bottom: 1px solid #252B35;
    spacing: 8px;
    padding: 3px 10px;
}

/* ===== Buttons & Variants ===== */
QPushButton, QToolButton {
    background-color: #21262E;
    color: #E2E8F0;
    border: none;
    border-radius: 6px;
    padding: 6px 10px;
}
QPushButton:hover, QToolButton:hover {
    background-color: #2B313C;
}
QPushButton:pressed, QToolButton:pressed {
    background-color: #1C2027;
}
QPushButton:checked, QToolButton:checked {
    background-color: rgba(59, 130, 246, 0.24);
    color: #60A5FA;
    border: 1px solid rgba(59, 130, 246, 0.50);
}

QPushButton[variant="primary"] {
    background-color: #3B82F6;
    color: #FFFFFF;
    font-weight: 600;
    padding: 6px 14px;
}
QPushButton[variant="primary"]:hover {
    background-color: #2563EB;
}

QPushButton[variant="danger"] {
    background-color: #7F1D1D;
    color: #FECACA;
}
QPushButton[variant="danger"]:hover {
    background-color: #991B1B;
}

QPushButton[variant="ghost"], QToolButton[variant="ghost"] {
    background-color: transparent;
    color: #94A3B8;
}
QPushButton[variant="ghost"]:hover, QToolButton[variant="ghost"]:hover {
    background-color: #21262E;
    color: #E2E8F0;
}

QPushButton[class="moduleBtn"] {
    background-color: transparent;
    text-align: left;
    padding: 7px 10px;
    border-radius: 6px;
    color: #94A3B8;
    font-weight: 500;
}
QPushButton[class="moduleBtn"]:hover {
    background-color: #21262E;
    color: #F1F5F9;
}
QPushButton[class="moduleBtn"]:checked {
    background-color: #21262E;
    color: #60A5FA;
    border-left: 3px solid #3B82F6;
    border-radius: 4px;
}

/* ===== Canvas ===== */
QGraphicsView {
    background-color: #0D0F12;
    border: none;
}

/* ===== Dock Widgets ===== */
QDockWidget {
    color: #CBD5E1;
    font-weight: 600;
}
QDockWidget::title {
    background-color: #16191E;
    padding: 7px 10px;
    border-bottom: 1px solid #21262E;
    text-align: left;
}

/* ===== Group Boxes ===== */
QGroupBox {
    background-color: #1C2027;
    border: 1px solid #252A34;
    border-radius: 8px;
    margin-top: 14px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #94A3B8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: #94A3B8;
}

/* ===== Lists ===== */
QListWidget {
    background-color: #111318;
    border: 1px solid #21262E;
    border-radius: 8px;
    padding: 4px;
    outline: none;
}
QListWidget::item {
    padding: 7px 10px;
    border-radius: 6px;
    margin-bottom: 2px;
}
QListWidget::item:hover {
    background-color: #1E222A;
}
QListWidget::item:selected {
    background-color: rgba(59, 130, 246, 0.24);
    color: #FFFFFF;
}

/* ===== Inputs ===== */
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QTextEdit {
    background-color: #111318;
    border: 1px solid #2B313C;
    border-radius: 6px;
    padding: 5px 8px;
    color: #E2E8F0;
}
QComboBox:hover, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #3B82F6;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QCheckBox {
    spacing: 6px;
    color: #CBD5E1;
}

/* ===== Sliders ===== */
QSlider::groove:horizontal {
    height: 4px;
    background: #2B313C;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #3B82F6;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #F8FAFC;
    border: 2px solid #3B82F6;
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 8px;
}
QSlider::handle:horizontal:hover {
    background: #FFFFFF;
}

/* ===== Tabs ===== */
QTabWidget::pane {
    border: 1px solid #252A34;
    background-color: #1C2027;
}
QTabBar::tab {
    background-color: #16191E;
    color: #94A3B8;
    padding: 7px 12px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #21262E;
    color: #60A5FA;
    font-weight: 600;
}

/* ===== Progress Bar ===== */
QProgressBar {
    background-color: #1E222A;
    border: 1px solid #2B313C;
    border-radius: 4px;
    text-align: center;
    height: 14px;
    font-size: 11px;
}
QProgressBar::chunk {
    background-color: #3B82F6;
    border-radius: 3px;
}

/* ===== Status Bar ===== */
QStatusBar {
    background-color: #111318;
    border-top: 1px solid #21262E;
    color: #94A3B8;
    font-size: 12px;
    padding: 2px 8px;
}
QStatusBar::item {
    border: none;
}

/* ===== Scrollbars ===== */
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #2B313C;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #475569;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QScrollBar:horizontal {
    background: transparent;
    height: 8px;
    margin: 2px;
}
QScrollBar::handle:horizontal {
    background: #2B313C;
    border-radius: 4px;
    min-width: 24px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}

/* ===== Tooltips ===== */
QToolTip {
    background-color: #1E2430;
    color: #F1F5F9;
    border: 1px solid #3B82F6;
    border-radius: 4px;
    padding: 4px 8px;
}
"""

LIGHT_STYLESHEET = """
QWidget {
    background-color: #F4F6F9;
    color: #1E293B;
    font-family: "Segoe UI", "Inter", system-ui, sans-serif;
    font-size: 13px;
}

QMainWindow::separator {
    background-color: #CBD5E1;
    width: 2px;
    height: 2px;
}

QMenuBar {
    background-color: #FFFFFF;
    border-bottom: 1px solid #DCE2EA;
    padding: 2px 6px;
}
QMenuBar::item {
    padding: 5px 10px;
    border-radius: 5px;
}
QMenuBar::item:selected {
    background-color: #E2E8F0;
}

QMenu {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 4px;
}
QMenu::item {
    padding: 6px 24px 6px 12px;
    border-radius: 5px;
}
QMenu::item:selected {
    background-color: #2563EB;
    color: #FFFFFF;
}

QToolBar {
    background-color: #FFFFFF;
    border: none;
    border-bottom: 1px solid #DCE2EA;
    spacing: 5px;
    padding: 4px 8px;
}
QToolBar#leftToolRail {
    border-bottom: none;
    border-right: 1px solid #DCE2EA;
    padding: 6px 4px;
    spacing: 3px;
}
QToolBar#optionsBar {
    background-color: #EEF2F7;
    border-bottom: 1px solid #DCE2EA;
    spacing: 8px;
    padding: 3px 10px;
}

QPushButton, QToolButton {
    background-color: #E2E8F0;
    color: #1E293B;
    border: none;
    border-radius: 6px;
    padding: 6px 10px;
}
QPushButton:hover, QToolButton:hover {
    background-color: #CBD5E1;
}
QPushButton:checked, QToolButton:checked {
    background-color: rgba(37, 99, 235, 0.16);
    color: #1D4ED8;
    border: 1px solid rgba(37, 99, 235, 0.45);
}

QPushButton[variant="primary"] {
    background-color: #2563EB;
    color: #FFFFFF;
    font-weight: 600;
    padding: 6px 14px;
}
QPushButton[variant="primary"]:hover {
    background-color: #1D4ED8;
}

QPushButton[variant="ghost"], QToolButton[variant="ghost"] {
    background-color: transparent;
    color: #475569;
}
QPushButton[variant="ghost"]:hover, QToolButton[variant="ghost"]:hover {
    background-color: #E2E8F0;
    color: #0F172A;
}

QPushButton[class="moduleBtn"] {
    background-color: transparent;
    text-align: left;
    padding: 7px 10px;
    border-radius: 6px;
    color: #475569;
    font-weight: 500;
}
QPushButton[class="moduleBtn"]:hover {
    background-color: #E2E8F0;
    color: #0F172A;
}
QPushButton[class="moduleBtn"]:checked {
    background-color: #E0ECFF;
    color: #1D4ED8;
    border-left: 3px solid #2563EB;
    border-radius: 4px;
}

QGraphicsView {
    background-color: #DCE2EA;
    border: none;
}

QDockWidget {
    color: #334155;
    font-weight: 600;
}
QDockWidget::title {
    background-color: #FFFFFF;
    padding: 7px 10px;
    border-bottom: 1px solid #DCE2EA;
    text-align: left;
}

QGroupBox {
    background-color: #FFFFFF;
    border: 1px solid #DCE2EA;
    border-radius: 8px;
    margin-top: 14px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #475569;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: #475569;
}

QListWidget {
    background-color: #FFFFFF;
    border: 1px solid #DCE2EA;
    border-radius: 8px;
    padding: 4px;
    outline: none;
}
QListWidget::item {
    padding: 7px 10px;
    border-radius: 6px;
    margin-bottom: 2px;
}
QListWidget::item:selected {
    background-color: #2563EB;
    color: #FFFFFF;
}

QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QTextEdit {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 5px 8px;
    color: #1E293B;
}
QComboBox:hover, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #2563EB;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #CBD5E1;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #2563EB;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #FFFFFF;
    border: 2px solid #2563EB;
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 8px;
}

QStatusBar {
    background-color: #FFFFFF;
    border-top: 1px solid #DCE2EA;
    color: #475569;
    font-size: 12px;
    padding: 2px 8px;
}
QStatusBar::item {
    border: none;
}

QProgressBar {
    background-color: #E2E8F0;
    border: 1px solid #CBD5E1;
    border-radius: 4px;
    text-align: center;
    height: 14px;
    font-size: 11px;
}
QProgressBar::chunk {
    background-color: #2563EB;
    border-radius: 3px;
}

QToolTip {
    background-color: #0F172A;
    color: #F8FAFC;
    border: 1px solid #2563EB;
    border-radius: 4px;
    padding: 4px 8px;
}
"""

APP_STYLESHEET = DARK_STYLESHEET


def get_stylesheet(theme: str = "dark") -> str:
    return LIGHT_STYLESHEET if str(theme).lower() == "light" else DARK_STYLESHEET
