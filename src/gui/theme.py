"""Commercial dark-slate stylesheet and visual tokens for TrackVision GUI."""

DARK_QSS = """
QMainWindow, QDialog {
    background-color: #0F172A;
    color: #E2E8F0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}

QWidget {
    color: #E2E8F0;
}

#Sidebar {
    background-color: #111827;
    border-right: 1px solid #1E293B;
}

#BrandTitle {
    font-size: 19px;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: 0.5px;
}

#BrandSubtitle {
    font-size: 11px;
    color: #94A3B8;
}

QPushButton#NavButton {
    background-color: transparent;
    color: #94A3B8;
    text-align: left;
    padding: 11px 16px;
    border: none;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
}

QPushButton#NavButton:hover {
    background-color: #1E293B;
    color: #F8FAFC;
}

QPushButton#NavButton[active="true"] {
    background-color: #1D4ED8;
    color: #FFFFFF;
}

QFrame#Card {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 10px;
}

QLabel#PageTitle {
    font-size: 22px;
    font-weight: 700;
    color: #F8FAFC;
}

QLabel#SectionTitle {
    font-size: 15px;
    font-weight: 600;
    color: #F1F5F9;
}

QLabel#MutedLabel {
    color: #94A3B8;
    font-size: 12px;
}

QLabel#StatValue {
    font-size: 24px;
    font-weight: 700;
    color: #38BDF8;
}

QPushButton {
    background-color: #334155;
    color: #F8FAFC;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 7px 14px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #475569;
}

QPushButton:disabled {
    background-color: #1E293B;
    color: #64748B;
    border-color: #334155;
}

QPushButton#PrimaryButton {
    background-color: #2563EB;
    border-color: #3B82F6;
    color: #FFFFFF;
}

QPushButton#PrimaryButton:hover {
    background-color: #1D4ED8;
}

QPushButton#DangerButton {
    background-color: #991B1B;
    border-color: #DC2626;
    color: #FFFFFF;
}

QPushButton#DangerButton:hover {
    background-color: #7F1D1D;
}

QPushButton#SuccessButton {
    background-color: #15803D;
    border-color: #22C55E;
    color: #FFFFFF;
}

QPushButton#SuccessButton:hover {
    background-color: #166534;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #0F172A;
    color: #F8FAFC;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 10px;
}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: #3B82F6;
}

QListWidget, QTableWidget, QPlainTextEdit, QTextEdit {
    background-color: #0F172A;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 8px;
}

QListWidget::item {
    padding: 6px;
    border-radius: 6px;
}

QListWidget::item:selected {
    background-color: #1E40AF;
    color: #FFFFFF;
}

QHeaderView::section {
    background-color: #1E293B;
    color: #CBD5E1;
    padding: 6px;
    border: none;
    border-bottom: 1px solid #334155;
    font-weight: 600;
}

QProgressBar {
    background-color: #0F172A;
    border: 1px solid #334155;
    border-radius: 6px;
    text-align: center;
    height: 22px;
    color: #F8FAFC;
    font-weight: 600;
}

QProgressBar::chunk {
    background-color: #2563EB;
    border-radius: 5px;
}

QGroupBox {
    border: 1px solid #334155;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 14px;
    font-weight: 600;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #93C5FD;
}
"""
