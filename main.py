import ctypes
import sys
from pathlib import Path

from PySide6.QtCore import (
    QEasingCurve,
    QPointF,
    QParallelAnimationGroup,
    QPropertyAnimation,
    Qt,
    QSize,
    QTimer,
)
from PySide6.QtGui import (
    QColor, QFont, QIcon, QLinearGradient, QPainter, QPen, QRadialGradient,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

BASE_DIR = Path(__file__).resolve().parent
ICON_DIR = BASE_DIR / "assets" / "icons"
HERO_IMAGE = BASE_DIR / "assets" / "hero-orb.svg"


def icon(name: str) -> QIcon:
    """Load an SVG icon from the app's assets folder."""
    path = ICON_DIR / name
    return QIcon(str(path)) if path.exists() else QIcon()


def find_roblox_window_title():
    """Return the title of a visible Roblox game window, or None.

    This only reads top-level window titles. It does not interact with
    Roblox, inspect game memory, or automate gameplay.
    """
    if sys.platform != "win32":
        return None

    try:
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        matches = []

        enum_windows_proc = ctypes.WINFUNCTYPE(
            wintypes.BOOL, wintypes.HWND, wintypes.LPARAM
        )

        def visit_window(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd):
                return True

            title_length = user32.GetWindowTextLengthW(hwnd)
            if title_length <= 0:
                return True

            title_buffer = ctypes.create_unicode_buffer(title_length + 1)
            user32.GetWindowTextW(hwnd, title_buffer, len(title_buffer))
            title = title_buffer.value.strip()
            lowered = title.casefold()

            # Ignore Studio so opening the editor alone does not count as
            # an active Roblox game window.
            if "roblox" in lowered and "studio" not in lowered:
                matches.append(title)

            return True

        callback = enum_windows_proc(visit_window)
        user32.EnumWindows(callback, 0)
        return matches[0] if matches else None
    except (AttributeError, OSError):
        return None


class Card(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")


class StatusPulseIndicator(QWidget):
    """Status dot that emits a short expanding ring when its state changes."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(28, 24)
        self._online = False
        self._wave_frame = 24
        self._wave_timer = QTimer(self)
        self._wave_timer.setInterval(16)
        self._wave_timer.timeout.connect(self._advance_wave)

    def set_online(self, online, animate=False):
        changed = self._online != bool(online)
        self._online = bool(online)
        if changed and animate:
            self._wave_frame = 0
            self._wave_timer.start()
        self.update()

    def _advance_wave(self):
        self._wave_frame += 1
        if self._wave_frame >= 24:
            self._wave_frame = 24
            self._wave_timer.stop()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        center = QPointF(self.width() / 2, self.height() / 2)
        color = QColor("#61d6a5" if self._online else "#d6a45f")

        # A faint halo keeps the status dot visible without drawing attention.
        halo = QColor(color)
        halo.setAlpha(34)
        painter.setPen(Qt.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(center, 8.0, 8.0)

        # Two light rings create a tiny shockwave when Roblox opens or closes.
        if self._wave_frame < 24:
            progress = self._wave_frame / 24.0
            wave = QColor(color)
            wave.setAlpha(round(175 * (1.0 - progress)))
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(wave, max(0.8, 1.8 * (1.0 - progress))))
            painter.drawEllipse(center, 4.5 + progress * 8.0,
                                4.5 + progress * 8.0)

            if self._wave_frame >= 6:
                trail_progress = (self._wave_frame - 6) / 24.0
                if trail_progress < 1.0:
                    trail = QColor(color)
                    trail.setAlpha(round(105 * (1.0 - trail_progress)))
                    painter.setPen(
                        QPen(trail, max(0.7, 1.4 * (1.0 - trail_progress)))
                    )
                    radius = 4.5 + trail_progress * 8.0
                    painter.drawEllipse(center, radius, radius)

        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(center, 4.2, 4.2)
        painter.end()


class MotionButton(QPushButton):
    """Button with animated icon scaling and a soft purple hover/press glow."""

    def __init__(self, label="", parent=None):
        super().__init__(label, parent)
        self.setCursor(Qt.PointingHandCursor)
        self._base_icon_size = QSize(18, 18)
        self._motion_group = None

        self._shadow_effect = QGraphicsDropShadowEffect(self)
        self._shadow_effect.setBlurRadius(0)
        self._shadow_effect.setOffset(0, 2)
        self._shadow_effect.setColor(QColor(155, 130, 255, 0))
        self.setGraphicsEffect(self._shadow_effect)

    def set_motion_icon_size(self, size):
        self._base_icon_size = QSize(size, size)
        self.setIconSize(self._base_icon_size)

    def _animate_feedback(self, icon_scale, blur, alpha, duration, curve):
        if self._motion_group is not None:
            self._motion_group.stop()

        group = QParallelAnimationGroup(self)

        if not self.icon().isNull():
            target_size = QSize(
                max(10, round(self._base_icon_size.width() * icon_scale)),
                max(10, round(self._base_icon_size.height() * icon_scale)),
            )
            icon_animation = QPropertyAnimation(self, b"iconSize", group)
            icon_animation.setDuration(duration)
            icon_animation.setStartValue(self.iconSize())
            icon_animation.setEndValue(target_size)
            icon_animation.setEasingCurve(curve)
            group.addAnimation(icon_animation)

        shadow_animation = QPropertyAnimation(
            self._shadow_effect, b"blurRadius", group
        )
        shadow_animation.setDuration(duration)
        shadow_animation.setStartValue(self._shadow_effect.blurRadius())
        shadow_animation.setEndValue(blur)
        shadow_animation.setEasingCurve(curve)
        group.addAnimation(shadow_animation)

        color_animation = QPropertyAnimation(
            self._shadow_effect, b"color", group
        )
        color_animation.setDuration(duration)
        color_animation.setStartValue(self._shadow_effect.color())
        color_animation.setEndValue(QColor(155, 130, 255, alpha))
        color_animation.setEasingCurve(curve)
        group.addAnimation(color_animation)

        self._motion_group = group
        group.start()

    def enterEvent(self, event):
        self._animate_feedback(1.14, 15, 90, 170, QEasingCurve.OutCubic)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._animate_feedback(1.0, 0, 0, 160, QEasingCurve.OutCubic)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        self._animate_feedback(0.88, 18, 135, 90, QEasingCurve.OutCubic)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if self.underMouse():
            self._animate_feedback(1.20, 19, 135, 145, QEasingCurve.OutBack)
            QTimer.singleShot(130, self._settle_hover)
        else:
            self._animate_feedback(1.0, 0, 0, 150, QEasingCurve.OutCubic)

    def _settle_hover(self):
        if self.underMouse() and not self.isDown():
            self._animate_feedback(1.14, 15, 90, 140, QEasingCurve.OutCubic)


class NavButton(MotionButton):
    def __init__(self, label, icon_name, active=False):
        super().__init__(label)
        self.setObjectName("NavButton")
        self.setCheckable(True)
        self.setChecked(active)
        self.setIcon(icon(icon_name))
        self.set_motion_icon_size(18)


class AmbientBackground(QWidget):
    """Fixed, translucent violet light behind the interface."""

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        bounds = self.rect()
        painter.fillRect(bounds, QColor("#0b0d14"))

        upper_glow = QRadialGradient(
            QPointF(bounds.width() * 0.82, bounds.height() * 0.14),
            max(bounds.width(), bounds.height()) * 0.82,
        )
        upper_glow.setColorAt(0.0, QColor(137, 101, 255, 48))
        upper_glow.setColorAt(0.48, QColor(115, 83, 224, 22))
        upper_glow.setColorAt(1.0, QColor(115, 83, 224, 0))
        painter.fillRect(bounds, upper_glow)

        lower_glow = QRadialGradient(
            QPointF(bounds.width() * 0.18, bounds.height() * 0.90),
            max(bounds.width(), bounds.height()) * 0.68,
        )
        lower_glow.setColorAt(0.0, QColor(107, 79, 215, 30))
        lower_glow.setColorAt(0.55, QColor(91, 68, 184, 12))
        lower_glow.setColorAt(1.0, QColor(91, 68, 184, 0))
        painter.fillRect(bounds, lower_glow)
        painter.end()


class GradientPanel(QFrame):
    """A static, restrained violet gradient for the main hero card."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Hero")
        self.setAttribute(Qt.WA_StyledBackground, False)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect().adjusted(0, 0, -1, -1)
        gradient = QLinearGradient(
            QPointF(rect.topLeft()), QPointF(rect.bottomRight())
        )
        gradient.setColorAt(0.0, QColor("#19172d"))
        gradient.setColorAt(0.52, QColor("#241e39"))
        gradient.setColorAt(1.0, QColor("#302448"))
        painter.setBrush(gradient)
        painter.setPen(QPen(QColor("#403458"), 1))
        painter.drawRoundedRect(rect, 16, 16)
        painter.end()


class JaneWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Jane")
        self.resize(1180, 760)
        self.setMinimumSize(900, 620)

        self.pages = QStackedWidget()
        self.nav_buttons = []
        self.hero_panel = None
        self._intro_buttons = []
        self._intro_animations = []
        self._window_fade_animation = None

        root = AmbientBackground()
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(14)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(218)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 20, 16, 16)
        side.setSpacing(10)

        brand_row = QHBoxLayout()
        mark = QLabel("J")
        mark.setObjectName("BrandMark")
        mark.setAlignment(Qt.AlignCenter)
        mark.setFixedSize(38, 38)

        brand_text = QVBoxLayout()
        brand_text.setSpacing(0)
        brand = QLabel("jane")
        brand.setObjectName("Brand")
        subtitle = QLabel("SOL'S RNG COMPANION")
        subtitle.setObjectName("Eyebrow")
        brand_text.addWidget(brand)
        brand_text.addWidget(subtitle)

        brand_row.addWidget(mark)
        brand_row.addLayout(brand_text)
        brand_row.addStretch()
        side.addLayout(brand_row)
        side.addSpacing(26)

        section = QLabel("MENU")
        section.setObjectName("SectionLabel")
        side.addWidget(section)

        nav_items = [
            ("Overview", "overview.svg", 0),
            ("Auras", "auras.svg", 1),
            ("Inventory", "inventory.svg", 2),
            ("Settings", "settings.svg", 3),
        ]
        for label, icon_name, index in nav_items:
            button = self.register_intro_button(
                NavButton(label, icon_name, index == 0)
            )
            button.clicked.connect(
                lambda checked=False, i=index: self.navigate(i)
            )
            side.addWidget(button)
            self.nav_buttons.append(button)

        side.addStretch()

        connection = Card()
        connection_layout = QVBoxLayout(connection)
        connection_layout.setContentsMargins(12, 12, 12, 12)
        connection_layout.setSpacing(6)

        connection_title = QLabel("ROBLOX STATUS")
        connection_title.setObjectName("Eyebrow")
        self.session_status = QLabel("Not detected")
        self.session_status.setObjectName("StatusOffline")
        self.roblox_indicator = StatusPulseIndicator()
        status_row = QHBoxLayout()
        status_row.setContentsMargins(0, 0, 0, 0)
        status_row.setSpacing(4)
        status_row.addWidget(self.session_status)
        status_row.addWidget(self.roblox_indicator)
        status_row.addStretch()

        self.session_note = QLabel("Open the Roblox game to detect it.")
        self.session_note.setObjectName("SmallMuted")
        self.session_note.setWordWrap(True)

        connection_layout.addWidget(connection_title)
        connection_layout.addLayout(status_row)
        connection_layout.addWidget(self.session_note)
        side.addWidget(connection)

        footer = QLabel("JANE  /  DESKTOP")
        footer.setObjectName("Footer")
        side.addWidget(footer)

        content = QVBoxLayout()
        content.setContentsMargins(8, 4, 4, 4)
        content.setSpacing(14)

        topbar = QHBoxLayout()
        page_heading = QVBoxLayout()
        page_heading.setSpacing(3)

        self.page_title = QLabel("Overview")
        self.page_title.setObjectName("PageTitle")
        self.page_subtitle = QLabel("Session, auras and inventory.")
        self.page_subtitle.setObjectName("Muted")

        page_heading.addWidget(self.page_title)
        page_heading.addWidget(self.page_subtitle)
        topbar.addLayout(page_heading)
        topbar.addStretch()

        content.addLayout(topbar)

        self.pages.addWidget(self.build_overview())
        self.pages.addWidget(
            self.build_placeholder(
                "Auras",
                "Your tracked auras will appear here.",
            )
        )
        self.pages.addWidget(
            self.build_placeholder(
                "Inventory",
                "Your items, potions and gear will appear here.",
            )
        )
        self.pages.addWidget(self.build_settings())
        content.addWidget(self.pages, 1)

        root_layout.addWidget(sidebar)
        content_widget = QWidget()
        content_widget.setLayout(content)
        root_layout.addWidget(content_widget, 1)

        self.setCentralWidget(root)
        self.apply_style()

        # Keep the text fully visible; only the controls expand into place.
        self._prepare_intro_animation()

        # Window-title detection runs while Jane is open.
        self.roblox_timer = QTimer(self)
        self.roblox_timer.setInterval(1500)
        self.roblox_timer.timeout.connect(self.refresh_roblox_status)
        self.roblox_timer.start()
        self.refresh_roblox_status()

    def register_intro_button(self, button):
        """Hide a control initially so it can expand smoothly during startup."""
        self._intro_buttons.append(button)
        button.setMaximumHeight(0)
        return button

    def _prepare_intro_animation(self):
        self.setWindowOpacity(0.0)

    def start_intro_animation(self):
        """Fade in place, then gently expand the interactive controls."""
        self.setWindowOpacity(0.0)

        # No geometry tween: the window stays anchored, avoiding the drifting
        # sensation caused by resizing and moving the whole application.
        self._window_fade_animation = QPropertyAnimation(
            self, b"windowOpacity", self
        )
        self._window_fade_animation.setDuration(520)
        self._window_fade_animation.setStartValue(0.0)
        self._window_fade_animation.setEndValue(1.0)
        self._window_fade_animation.setEasingCurve(QEasingCurve.OutCubic)
        self._window_fade_animation.start()

        # Reveal controls with a calm, non-overshooting expansion.
        for index, button in enumerate(self._intro_buttons):
            target_height = max(40, button.sizeHint().height())
            animation = QPropertyAnimation(button, b"maximumHeight", self)
            animation.setDuration(460)
            animation.setStartValue(0)
            animation.setEndValue(target_height)
            animation.setEasingCurve(QEasingCurve.OutCubic)
            self._intro_animations.append(animation)
            QTimer.singleShot(150 + index * 85, animation.start)

    def navigate(self, index):
        self.pages.setCurrentIndex(index)
        titles = [
            ("Overview", "Session, auras and inventory."),
            ("Auras", "Your tracked auras."),
            ("Inventory", "Items, potions and gear."),
            ("Settings", "Jane preferences."),
        ]
        self.page_title.setText(titles[index][0])
        self.page_subtitle.setText(titles[index][1])

        for i, button in enumerate(self.nav_buttons):
            button.setChecked(i == index)

    def refresh_roblox_status(self):
        window_title = find_roblox_window_title()
        connected = window_title is not None

        previous_state = getattr(self, "_roblox_detected", None)
        self.roblox_indicator.set_online(
            connected,
            animate=previous_state is not None and previous_state != connected,
        )
        self._roblox_detected = connected

        self.session_status.setText(
            "Roblox detected" if connected else "Not detected"
        )
        self.session_status.setObjectName(
            "StatusOnline" if connected else "StatusOffline"
        )
        self.session_status.style().unpolish(self.session_status)
        self.session_status.style().polish(self.session_status)

        self.session_note.setText(
            f"Window: {window_title}"
            if connected
            else "Open the Roblox game to detect it."
        )

        self.session_metric_value.setText(
            "Detected" if connected else "Not detected"
        )
        self.session_metric_note.setText(
            "Roblox game window is open"
            if connected
            else "Waiting for the Roblox game"
        )

    def metric_card(self, label, value, hint):
        card = Card()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 15, 16, 15)
        layout.setSpacing(7)

        top = QLabel(label.upper())
        top.setObjectName("Eyebrow")
        number = QLabel(value)
        number.setObjectName("MetricValue")
        note = QLabel(hint)
        note.setObjectName("SmallMuted")

        layout.addWidget(top)
        layout.addWidget(number)
        layout.addWidget(note)

        if label == "Roblox":
            self.session_metric_value = number
            self.session_metric_note = note

        return card

    def build_overview(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(14)

        hero = GradientPanel()
        self.hero_panel = hero
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(24, 22, 24, 22)

        hero_text = QVBoxLayout()
        hero_text.setSpacing(7)

        eyebrow = QLabel("YOUR WORKSPACE")
        eyebrow.setObjectName("EyebrowAccent")
        title = QLabel("Sol's RNG, in one place.")
        title.setObjectName("HeroTitle")
        description = QLabel(
            "Track auras, manage inventory, and see when Roblox is open."
        )
        description.setObjectName("HeroDescription")
        description.setWordWrap(True)

        hero_text.addWidget(eyebrow)
        hero_text.addWidget(title)
        hero_text.addWidget(description)
        hero_text.addSpacing(8)

        settings_button = MotionButton("Open settings")
        settings_button.setObjectName("PrimaryButton")
        settings_button.setIcon(icon("settings.svg"))
        settings_button.set_motion_icon_size(16)
        settings_button.setFixedWidth(178)
        self.register_intro_button(settings_button)
        settings_button.clicked.connect(lambda: self.navigate(3))
        hero_text.addWidget(settings_button)

        hero_layout.addLayout(hero_text, 1)

        hero_art = QLabel()
        hero_art.setAlignment(Qt.AlignCenter)
        hero_art.setFixedSize(116, 116)
        if HERO_IMAGE.exists():
            hero_art.setPixmap(icon_from_path(HERO_IMAGE).pixmap(QSize(116, 116)))
        hero_layout.addWidget(hero_art)
        layout.addWidget(hero)

        metrics = QGridLayout()
        metrics.setSpacing(12)
        metrics.addWidget(
            self.metric_card("Tracked auras", "0", "No auras tracked yet"),
            0,
            0,
        )
        metrics.addWidget(
            self.metric_card("Inventory items", "0", "No items recorded yet"),
            0,
            1,
        )
        metrics.addWidget(
            self.metric_card("Roblox", "Not detected", "Waiting for the Roblox game"),
            0,
            2,
        )
        layout.addLayout(metrics)

        lower = QHBoxLayout()
        lower.setSpacing(12)

        activity = Card()
        activity_layout = QVBoxLayout(activity)
        activity_layout.setContentsMargins(17, 16, 17, 16)
        activity_layout.setSpacing(10)

        activity_title = QLabel("Recent activity")
        activity_title.setObjectName("CardTitle")
        activity_hint = QLabel("New discoveries will show up here.")
        activity_hint.setObjectName("Muted")
        empty = QLabel("No recent activity")
        empty.setObjectName("EmptyState")
        empty.setAlignment(Qt.AlignCenter)

        activity_layout.addWidget(activity_title)
        activity_layout.addWidget(activity_hint)
        activity_layout.addWidget(empty, 1)

        shortcuts = Card()
        shortcuts_layout = QVBoxLayout(shortcuts)
        shortcuts_layout.setContentsMargins(17, 16, 17, 16)
        shortcuts_layout.setSpacing(10)

        shortcuts_title = QLabel("Shortcuts")
        shortcuts_title.setObjectName("CardTitle")
        shortcuts_layout.addWidget(shortcuts_title)

        shortcut_items = [
            ("Browse auras", "auras.svg", 1),
            ("Open inventory", "inventory.svg", 2),
            ("Jane settings", "settings.svg", 3),
        ]
        for label, icon_name, target in shortcut_items:
            button = MotionButton(label)
            button.setObjectName("QuickButton")
            button.setIcon(icon(icon_name))
            button.set_motion_icon_size(18)
            self.register_intro_button(button)
            button.clicked.connect(
                lambda checked=False, i=target: self.navigate(i)
            )
            shortcuts_layout.addWidget(button)

        shortcuts_layout.addStretch()
        lower.addWidget(activity, 1)
        lower.addWidget(shortcuts, 1)
        layout.addLayout(lower, 1)
        return page

    def build_placeholder(self, title_text, description_text):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)

        card = Card()
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(24, 24, 24, 24)

        heading = QLabel(title_text)
        heading.setObjectName("CardTitle")
        description = QLabel(description_text)
        description.setObjectName("Muted")
        description.setWordWrap(True)
        empty = QLabel("Nothing to show yet.")
        empty.setObjectName("EmptyState")
        empty.setAlignment(Qt.AlignCenter)

        card_layout.addWidget(heading)
        card_layout.addWidget(description)
        card_layout.addWidget(empty, 1)
        layout.addWidget(card, 1)
        return page

    def build_settings(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)

        card = Card()
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(22, 20, 22, 20)
        card_layout.setSpacing(12)

        title = QLabel("General")
        title.setObjectName("CardTitle")
        note = QLabel(
            "More options will be added as Jane's features are built."
        )
        note.setObjectName("Muted")
        note.setWordWrap(True)

        app_name = QLabel("Application name")
        app_name.setObjectName("FieldLabel")
        name_input = QLineEdit("Jane")
        name_input.setObjectName("TextInput")
        name_input.setReadOnly(True)

        card_layout.addWidget(title)
        card_layout.addWidget(note)
        card_layout.addSpacing(8)
        card_layout.addWidget(app_name)
        card_layout.addWidget(name_input)
        card_layout.addStretch()

        layout.addWidget(card, 1)
        return page

    def apply_style(self):
        self.setStyleSheet("""
            QMainWindow {
                background: #0b0d14;
            }
            QWidget {
                background: transparent;
                color: #edf0fa;
                font-family: 'Segoe UI';
                font-size: 10pt;
            }
            QLabel { background: transparent; }
            #Sidebar {
                background: #101521;
                border: 1px solid #222a3b;
                border-radius: 16px;
            }
            #BrandMark {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #b7a4ff, stop:1 #805fff);
                color: #0b0d14;
                border-radius: 11px;
                font-size: 21pt;
                font-weight: 800;
            }
            #Brand {
                color: #f4f1ff;
                font-size: 19pt;
                font-weight: 750;
            }
            #Eyebrow, #SectionLabel {
                color: #778198;
                font-size: 8pt;
                font-weight: 700;
                letter-spacing: 1px;
            }
            #SectionLabel { padding: 0 8px 5px 8px; }
            #NavButton {
                color: #9aa3b8;
                background: transparent;
                border: 0;
                border-radius: 9px;
                text-align: left;
                padding: 12px 10px;
                spacing: 12px;
                font-weight: 600;
            }
            #NavButton:hover {
                background: #1a2131;
                color: #f0edff;
            }
            #NavButton:checked {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #332951, stop:1 #26203f);
                border: 1px solid #4c3c72;
                color: #d0c4ff;
            }
            #NavButton:pressed {
                background: #3c2f5e;
                padding-top: 14px;
                padding-bottom: 10px;
            }
            #Card {
                background: #121824;
                border: 1px solid #252d40;
                border-radius: 14px;
            }
            #PageTitle {
                color: #f3f4fb;
                font-size: 22pt;
                font-weight: 750;
            }
            #Muted, #SmallMuted { color: #8992a8; }
            #SmallMuted { font-size: 9pt; }
            #Hero {
                border: 0;
                border-radius: 16px;
            }
            #EyebrowAccent {
                color: #b5a5ff;
                font-size: 8pt;
                font-weight: 800;
                letter-spacing: 1.3px;
            }
            #HeroTitle {
                color: #f7f4ff;
                font-size: 23pt;
                font-weight: 750;
            }
            #HeroDescription {
                color: #aaa6c2;
                font-size: 10pt;
            }
            #PrimaryButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #b19aff, stop:1 #8565ed);
                color: #11101a;
                border: 0;
                border-radius: 8px;
                padding: 10px 14px;
                font-weight: 750;
            }
            #PrimaryButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #c0afff, stop:1 #967aff);
            }
            #PrimaryButton:pressed {
                background: #7659d3;
                padding-top: 12px;
                padding-bottom: 8px;
            }
            #MetricValue {
                color: #f3f4fb;
                font-size: 19pt;
                font-weight: 750;
            }
            #CardTitle {
                color: #eef0f8;
                font-size: 13pt;
                font-weight: 700;
            }
            #EmptyState { color: #727d94; font-size: 11pt; }
            #QuickButton {
                background: #191f2d;
                color: #c6cde0;
                border: 1px solid #293247;
                border-radius: 9px;
                padding: 12px;
                text-align: left;
                spacing: 12px;
            }
            #QuickButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #292440, stop:1 #211d35);
                border-color: #7462aa;
                color: #e2dbff;
            }
            #QuickButton:pressed {
                background: #33294f;
                border-color: #9b82ff;
                padding-top: 14px;
                padding-bottom: 10px;
            }
            #StatusOffline {
                color: #e4b879;
                font-weight: 700;
            }
            #StatusOnline {
                color: #61d6a5;
                font-weight: 700;
            }
            #Footer {
                color: #606b80;
                font-size: 8pt;
                padding-top: 10px;
            }
            #FieldLabel {
                color: #aeb6c9;
                font-weight: 600;
            }
            #TextInput {
                background: #0d121c;
                border: 1px solid #30394d;
                border-radius: 8px;
                padding: 10px;
                color: #e9eafa;
            }
        """)


def icon_from_path(path: Path) -> QIcon:
    return QIcon(str(path))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    window = JaneWindow()
    window.show()
    QTimer.singleShot(0, window.start_intro_animation)
    sys.exit(app.exec())
