import sys
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFrame, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGridLayout, QStackedWidget, QListWidget,
    QListWidgetItem, QLineEdit, QProgressBar, QSizePolicy
)

BG = "#0b0d14"
PANEL = "#121622"
PANEL_ALT = "#171d2b"
BORDER = "#252c3d"
TEXT = "#edf0fa"
MUTED = "#8992a8"
ACCENT = "#9b82ff"
GREEN = "#61d6a5"


class Card(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")


class NavButton(QPushButton):
    def __init__(self, label, active=False):
        super().__init__(label)
        self.setCheckable(True)
        self.setChecked(active)
        self.setCursor(Qt.PointingHandCursor)
        self.setObjectName("NavButton")


class JaneWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Jane — Sol's RNG Companion")
        self.resize(1180, 760)
        self.setMinimumSize(900, 620)
        self.pages = QStackedWidget()
        self.nav_buttons = []

        root = QWidget()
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

        section = QLabel("WORKSPACE")
        section.setObjectName("SectionLabel")
        side.addWidget(section)

        nav_items = [("Overview", 0), ("Auras", 1), ("Inventory", 2), ("Settings", 3)]
        for label, index in nav_items:
            button = NavButton("   " + label, index == 0)
            button.clicked.connect(lambda checked=False, i=index: self.navigate(i))
            side.addWidget(button)
            self.nav_buttons.append(button)

        side.addStretch()
        connection = Card()
        connection_layout = QVBoxLayout(connection)
        connection_layout.setContentsMargins(12, 12, 12, 12)
        connection_layout.setSpacing(6)
        connection_title = QLabel("SESSION STATUS")
        connection_title.setObjectName("Eyebrow")
        status = QLabel("●  Not connected")
        status.setObjectName("StatusOffline")
        status_note = QLabel("Open Roblox to get started.")
        status_note.setObjectName("SmallMuted")
        status_note.setWordWrap(True)
        connection_layout.addWidget(connection_title)
        connection_layout.addWidget(status)
        connection_layout.addWidget(status_note)
        side.addWidget(connection)

        footer = QLabel("JANE  •  EARLY ACCESS")
        footer.setObjectName("Footer")
        side.addWidget(footer)

        content = QVBoxLayout()
        content.setContentsMargins(8, 4, 4, 4)
        content.setSpacing(14)
        topbar = QHBoxLayout()
        page_heading = QVBoxLayout()
        self.page_title = QLabel("Overview")
        self.page_title.setObjectName("PageTitle")
        self.page_subtitle = QLabel("Your Sol's RNG workspace at a glance.")
        self.page_subtitle.setObjectName("Muted")
        page_heading.addWidget(self.page_title)
        page_heading.addWidget(self.page_subtitle)
        topbar.addLayout(page_heading)
        topbar.addStretch()
        self.profile = QLabel("VN")
        self.profile.setObjectName("Profile")
        self.profile.setAlignment(Qt.AlignCenter)
        self.profile.setFixedSize(40, 40)
        topbar.addWidget(self.profile)
        content.addLayout(topbar)

        self.pages.addWidget(self.build_overview())
        self.pages.addWidget(self.build_placeholder("Aura tracker", "Your discovered and tracked auras will appear here."))
        self.pages.addWidget(self.build_placeholder("Inventory", "Keep track of your items, potions, and gear here."))
        self.pages.addWidget(self.build_settings())
        content.addWidget(self.pages, 1)

        root_layout.addWidget(sidebar)
        content_widget = QWidget()
        content_widget.setLayout(content)
        root_layout.addWidget(content_widget, 1)
        self.setCentralWidget(root)
        self.apply_style()

    def navigate(self, index):
        self.pages.setCurrentIndex(index)
        titles = [
            ("Overview", "Your Sol's RNG workspace at a glance."),
            ("Auras", "Track the auras that matter to you."),
            ("Inventory", "A clearer view of your items and gear."),
            ("Settings", "Make Jane work the way you prefer.")
        ]
        self.page_title.setText(titles[index][0])
        self.page_subtitle.setText(titles[index][1])
        for i, button in enumerate(self.nav_buttons):
            button.setChecked(i == index)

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
        return card

    def build_overview(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(14)

        hero = QFrame()
        hero.setObjectName("Hero")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(24, 22, 24, 22)
        hero_text = QVBoxLayout()
        eyebrow = QLabel("WELCOME BACK")
        eyebrow.setObjectName("EyebrowAccent")
        title = QLabel("Make every roll count.")
        title.setObjectName("HeroTitle")
        description = QLabel("Jane keeps your Sol's RNG progress organized in one place.")
        description.setObjectName("HeroDescription")
        description.setWordWrap(True)
        hero_text.addWidget(eyebrow)
        hero_text.addWidget(title)
        hero_text.addWidget(description)
        hero_text.addSpacing(8)
        start_button = QPushButton("  Get started  →")
        start_button.setObjectName("PrimaryButton")
        start_button.setCursor(Qt.PointingHandCursor)
        start_button.clicked.connect(lambda: self.navigate(3))
        start_button.setFixedWidth(142)
        hero_text.addWidget(start_button)
        hero_layout.addLayout(hero_text, 1)
        orb = QLabel("✦")
        orb.setObjectName("HeroOrb")
        orb.setAlignment(Qt.AlignCenter)
        orb.setFixedSize(112, 112)
        hero_layout.addWidget(orb)
        layout.addWidget(hero)

        metrics = QGridLayout()
        metrics.setSpacing(12)
        metrics.addWidget(self.metric_card("Tracked auras", "—", "Nothing tracked yet"), 0, 0)
        metrics.addWidget(self.metric_card("Inventory items", "—", "Waiting for setup"), 0, 1)
        metrics.addWidget(self.metric_card("Session", "Offline", "Roblox not detected"), 0, 2)
        layout.addLayout(metrics)

        lower = QHBoxLayout()
        lower.setSpacing(12)
        activity = Card()
        activity_layout = QVBoxLayout(activity)
        activity_layout.setContentsMargins(17, 16, 17, 16)
        activity_layout.setSpacing(10)
        activity_title = QLabel("Recent activity")
        activity_title.setObjectName("CardTitle")
        activity_hint = QLabel("Your latest discoveries will show up here.")
        activity_hint.setObjectName("Muted")
        empty = QLabel("✧\n\nNo activity yet")
        empty.setObjectName("EmptyState")
        empty.setAlignment(Qt.AlignCenter)
        activity_layout.addWidget(activity_title)
        activity_layout.addWidget(activity_hint)
        activity_layout.addWidget(empty, 1)
        quick = Card()
        quick_layout = QVBoxLayout(quick)
        quick_layout.setContentsMargins(17, 16, 17, 16)
        quick_layout.setSpacing(10)
        quick_title = QLabel("Quick access")
        quick_title.setObjectName("CardTitle")
        quick_layout.addWidget(quick_title)
        for text, target in [("✦   Browse auras", 1), ("▦   View inventory", 2), ("⚙   Configure Jane", 3)]:
            button = QPushButton(text)
            button.setObjectName("QuickButton")
            button.setCursor(Qt.PointingHandCursor)
            button.clicked.connect(lambda checked=False, i=target: self.navigate(i))
            quick_layout.addWidget(button)
        quick_layout.addStretch()
        lower.addWidget(activity, 1)
        lower.addWidget(quick, 1)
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
        empty = QLabel("✧\n\nThis section is ready for the next build step.")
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
        note = QLabel("The first UI pass is in place. Settings will become configurable as features are added.")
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
            QMainWindow, QWidget { background: #0b0d14; color: #edf0fa; font-family: 'Segoe UI'; font-size: 10pt; }
            #Sidebar { background: #101521; border: 1px solid #222a3b; border-radius: 16px; }
            #BrandMark { background: #9b82ff; color: #0b0d14; border-radius: 11px; font-size: 21pt; font-weight: 800; }
            #Brand { color: #f4f1ff; font-size: 19pt; font-weight: 750; }
            #Eyebrow, #SectionLabel { color: #778198; font-size: 8pt; font-weight: 700; letter-spacing: 1px; }
            #SectionLabel { padding: 0 8px 5px 8px; }
            #NavButton { color: #9aa3b8; background: transparent; border: 0; border-radius: 9px; text-align: left; padding: 12px 8px; font-weight: 600; }
            #NavButton:hover { background: #1a2131; color: #f0edff; }
            #NavButton:checked { background: #292342; color: #c5b7ff; }
            #Card { background: #121824; border: 1px solid #252d40; border-radius: 14px; }
            #PageTitle { color: #f3f4fb; font-size: 22pt; font-weight: 750; }
            #Muted, #SmallMuted { color: #8992a8; }
            #SmallMuted { font-size: 9pt; }
            #Profile { background: #25213b; color: #c8bcff; border: 1px solid #514477; border-radius: 20px; font-weight: 700; }
            #Hero { background: #1a1930; border: 1px solid #393257; border-radius: 16px; }
            #EyebrowAccent { color: #b5a5ff; font-size: 8pt; font-weight: 800; letter-spacing: 1.3px; }
            #HeroTitle { color: #f7f4ff; font-size: 23pt; font-weight: 750; }
            #HeroDescription { color: #aaa6c2; font-size: 10pt; }
            #HeroOrb { background: #30284e; color: #c9baff; border: 1px solid #5b4d88; border-radius: 56px; font-size: 37pt; }
            #PrimaryButton { background: #9b82ff; color: #11101a; border: 0; border-radius: 8px; padding: 10px 12px; font-weight: 750; }
            #PrimaryButton:hover { background: #b09eff; }
            #MetricValue { color: #f3f4fb; font-size: 22pt; font-weight: 750; }
            #CardTitle { color: #eef0f8; font-size: 13pt; font-weight: 700; }
            #EmptyState { color: #727d94; font-size: 11pt; }
            #QuickButton { background: #191f2d; color: #c6cde0; border: 1px solid #293247; border-radius: 9px; padding: 12px; text-align: left; }
            #QuickButton:hover { background: #25213b; border-color: #574b82; color: #e2dbff; }
            #StatusOffline { color: #e4b879; font-weight: 700; }
            #Footer { color: #606b80; font-size: 8pt; padding-top: 10px; }
            #FieldLabel { color: #aeb6c9; font-weight: 600; }
            #TextInput { background: #0d121c; border: 1px solid #30394d; border-radius: 8px; padding: 10px; color: #e9eafa; }
        """)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    window = JaneWindow()
    window.show()
    sys.exit(app.exec())
