"""Main PySide6 desktop application window for TrackVision."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.config import (
    ModelPaths,
    PipelineConfig,
    enforce_offline_env,
    get_hardware_info,
    resolve_device,
)
from src.export.organizer import ExportSummary, export_outputs
from src.gui.dialogs import (
    ImageInspectorDialog,
    MergeClustersDialog,
    MoveToClusterDialog,
    RenameClusterDialog,
)
from src.gui.theme import DARK_QSS
from src.gui.worker import PipelineWorker, ThumbnailCache
from src.pipeline.runner import JobProgress
from src.review.store import ClusterState, ReviewSession



# Consistent dark styling for QComboBox controls and their popup lists.
# This is appended after the main application stylesheet so it overrides
# platform-default light popup colors on Windows.
DROPDOWN_QSS = r"""
QComboBox {
    background-color: #1B2638;
    color: #E8EEF8;
    border: 1px solid #40516B;
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 22px;
    selection-background-color: #2455C5;
    selection-color: #FFFFFF;
}
QComboBox:hover {
    background-color: #223149;
    border: 1px solid #58739A;
}
QComboBox:focus {
    border: 1px solid #4F83F1;
}
QComboBox:disabled {
    background-color: #182131;
    color: #8491A5;
    border-color: #303D51;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 26px;
    border-left: 1px solid #40516B;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
    background-color: #26364D;
}
QComboBox::drop-down:hover {
    background-color: #344B6B;
}
QComboBox QAbstractItemView {
    background-color: #111B2B;
    color: #E8EEF8;
    border: 1px solid #435675;
    outline: 0;
    padding: 4px;
    selection-background-color: #2455C5;
    selection-color: #FFFFFF;
}
QComboBox QAbstractItemView::item {
    background-color: #111B2B;
    color: #E8EEF8;
    min-height: 28px;
    padding: 7px 10px;
    border: 0;
}
QComboBox QAbstractItemView::item:hover {
    background-color: #263B5B;
    color: #FFFFFF;
}
QComboBox QAbstractItemView::item:selected {
    background-color: #2455C5;
    color: #FFFFFF;
}
QComboBox QAbstractItemView::item:disabled {
    background-color: #111B2B;
    color: #8290A6;
}
QComboBox QScrollBar:vertical {
    background-color: #111B2B;
    width: 10px;
    margin: 2px;
}
QComboBox QScrollBar::handle:vertical {
    background-color: #526782;
    min-height: 24px;
    border-radius: 4px;
}
QComboBox QScrollBar::handle:vertical:hover {
    background-color: #7188A8;
}
"""

def _make_stat_card(title: str, value: str = "0") -> tuple[QFrame, QLabel]:
    card = QFrame()
    card.setObjectName("Card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(16, 14, 16, 14)
    lbl_val = QLabel(value)
    lbl_val.setObjectName("StatValue")
    lbl_title = QLabel(title)
    lbl_title.setObjectName("MutedLabel")
    layout.addWidget(lbl_val)
    layout.addWidget(lbl_title)
    return card, lbl_val


class TrackVisionMainWindow(QMainWindow):
    """Commercial offline race-bike recognition & grouping desktop workspace."""

    def __init__(self, initial_job_dir: str | Path | None = None) -> None:
        super().__init__()
        enforce_offline_env()

        self.setWindowTitle("TrackVision — Offline Race Bike Identification & Grouping")
        self.resize(1340, 860)
        self.setMinimumSize(1080, 720)

        self.session: ReviewSession | None = None
        self.last_export: ExportSummary | None = None
        self.worker: PipelineWorker | None = None
        self.thumb_cache = ThumbnailCache(max_items=500)
        self._current_cluster_key: str | None = None  # cluster_id | "__MULTI__" | "__UNSORTED__"

        self._build_ui()
        self._refresh_environment_panel()

        if initial_job_dir is not None:
            self.load_job_directory(Path(initial_job_dir))

    # ------------------------------------------------------------------ #
    # UI Layout Construction
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(235)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(16, 20, 16, 16)
        side_layout.setSpacing(6)

        brand = QLabel("TRACKVISION")
        brand.setObjectName("BrandTitle")
        sub = QLabel("PICKLE IT NETWORK PVT. LTD.\nOffline AI Bike Grouping")
        sub.setObjectName("BrandSubtitle")
        side_layout.addWidget(brand)
        side_layout.addWidget(sub)
        side_layout.addSpacing(18)

        self.nav_buttons: list[QPushButton] = []
        pages = [
            ("Dashboard", 0),
            ("New / Resume Job", 1),
            ("Bike Clusters & Review", 2),
            ("Reports & Export", 3),
            ("Settings & Licenses", 4),
        ]
        for label, idx in pages:
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.clicked.connect(lambda _=False, i=idx: self.switch_page(i))
            side_layout.addWidget(btn)
            self.nav_buttons.append(btn)

        side_layout.addStretch()
        self.offline_badge = QLabel("● Offline Mode Enforced")
        self.offline_badge.setStyleSheet("color: #22C55E; font-size: 11px; font-weight: 600;")
        side_layout.addWidget(self.offline_badge)

        main_layout.addWidget(sidebar)

        # Main stacked workspace
        self.stack = QStackedWidget()
        main_layout.addWidget(self.stack, stretch=1)

        self.stack.addWidget(self._build_dashboard_page())
        self.stack.addWidget(self._build_job_page())
        self.stack.addWidget(self._build_review_page())
        self.stack.addWidget(self._build_reports_page())
        self.stack.addWidget(self._build_settings_page())

        self.switch_page(0)

    def switch_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        for idx, btn in enumerate(self.nav_buttons):
            btn.setProperty("active", "true" if idx == index else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    # ------------------------------------------------------------------ #
    # Page 0: Dashboard
    # ------------------------------------------------------------------ #
    def _build_dashboard_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(18)

        title = QLabel("Dashboard")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Local offline workspace for race-day motorcycle detection, multi-signal identification, clustering, and review."
        )
        subtitle.setObjectName("MutedLabel")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        # KPI cards
        kpi_grid = QGridLayout()
        kpi_grid.setSpacing(14)
        c1, self.kpi_total_images = _make_stat_card("Total Images in Active Job", "0")
        c2, self.kpi_bike_clusters = _make_stat_card("Identified Bike Clusters", "0")
        c3, self.kpi_multi_bikes = _make_stat_card("Multiple-Bike Photos", "0")
        c4, self.kpi_unsorted = _make_stat_card("Unsorted / Needs Review", "0")
        kpi_grid.addWidget(c1, 0, 0)
        kpi_grid.addWidget(c2, 0, 1)
        kpi_grid.addWidget(c3, 0, 2)
        kpi_grid.addWidget(c4, 0, 3)
        layout.addLayout(kpi_grid)

        # Quick Actions Card
        actions_card = QFrame()
        actions_card.setObjectName("Card")
        ac_layout = QHBoxLayout(actions_card)
        ac_layout.setContentsMargins(18, 16, 18, 16)

        btn_new = QPushButton("Start New Processing Job")
        btn_new.setObjectName("PrimaryButton")
        btn_new.clicked.connect(lambda: self.switch_page(1))

        btn_open = QPushButton("Open Existing Job Folder...")
        btn_open.clicked.connect(self._open_existing_job_dialog)

        self.btn_dash_review = QPushButton("Explore & Review Clusters")
        self.btn_dash_review.setEnabled(False)
        self.btn_dash_review.clicked.connect(lambda: self.switch_page(2))

        ac_layout.addWidget(btn_new)
        ac_layout.addWidget(btn_open)
        ac_layout.addWidget(self.btn_dash_review)
        ac_layout.addStretch()
        layout.addWidget(actions_card)

        # System & Offline Model Readiness Card
        sys_card = QFrame()
        sys_card.setObjectName("Card")
        sys_layout = QVBoxLayout(sys_card)
        sys_layout.setContentsMargins(18, 16, 18, 16)
        sec = QLabel("System & Local Model Readiness")
        sec.setObjectName("SectionTitle")
        self.dash_env_label = QLabel("Checking local hardware and model weights...")
        self.dash_env_label.setWordWrap(True)
        sys_layout.addWidget(sec)
        sys_layout.addWidget(self.dash_env_label)
        layout.addWidget(sys_card)

        self.dash_job_label = QLabel("No job loaded yet.")
        self.dash_job_label.setObjectName("MutedLabel")
        layout.addWidget(self.dash_job_label)
        layout.addStretch()
        return page

    # ------------------------------------------------------------------ #
    # Page 1: New / Resume Job & Live Progress
    # ------------------------------------------------------------------ #
    def _build_job_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(14)

        title = QLabel("New / Resume Processing Job")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        # Paths & Options Group
        cfg_group = QGroupBox("Job Folders & Processing Options")
        form = QFormLayout(cfg_group)
        form.setSpacing(10)

        # Input folder
        in_row = QHBoxLayout()
        self.input_dir_edit = QLineEdit()
        self.input_dir_edit.setPlaceholderText("Select folder containing race photographs...")
        in_browse = QPushButton("Browse...")
        in_browse.clicked.connect(self._browse_input_dir)
        in_row.addWidget(self.input_dir_edit, stretch=1)
        in_row.addWidget(in_browse)
        form.addRow("Input Photos Folder:", in_row)

        # Output / Job folder
        out_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setPlaceholderText("Select destination job/output folder...")
        out_browse = QPushButton("Browse...")
        out_browse.clicked.connect(self._browse_output_dir)
        out_row.addWidget(self.output_dir_edit, stretch=1)
        out_row.addWidget(out_browse)
        form.addRow("Output Job Folder:", out_row)

        # Options grid
        opts_row = QHBoxLayout()
        self.recursive_check = QCheckBox("Scan subfolders recursively")
        self.recursive_check.setChecked(True)
        self.ocr_check = QCheckBox("Run offline race-number OCR")
        self.ocr_check.setChecked(True)
        self.sheets_check = QCheckBox("Generate contact sheets")
        self.sheets_check.setChecked(True)
        opts_row.addWidget(self.recursive_check)
        opts_row.addWidget(self.ocr_check)
        opts_row.addWidget(self.sheets_check)
        opts_row.addStretch()
        form.addRow("Options:", opts_row)

        # Tuning controls
        tune_row = QHBoxLayout()
        self.bike_count_spin = QSpinBox()
        self.bike_count_spin.setRange(0, 5000)
        self.bike_count_spin.setSpecialValueText("Auto (no hint)")
        self.bike_count_spin.setValue(0)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "cpu", "cuda"])

        self.copy_mode_combo = QComboBox()
        self.copy_mode_combo.addItems(["copy", "hardlink"])

        self.det_batch_spin = QSpinBox()
        self.det_batch_spin.setRange(1, 64)
        self.det_batch_spin.setValue(4)

        self.emb_batch_spin = QSpinBox()
        self.emb_batch_spin.setRange(1, 128)
        self.emb_batch_spin.setValue(16)

        tune_row.addWidget(QLabel("Expected Bikes:"))
        tune_row.addWidget(self.bike_count_spin)
        tune_row.addSpacing(12)
        tune_row.addWidget(QLabel("Device:"))
        tune_row.addWidget(self.device_combo)
        tune_row.addSpacing(12)
        tune_row.addWidget(QLabel("Transfer:"))
        tune_row.addWidget(self.copy_mode_combo)
        tune_row.addSpacing(12)
        tune_row.addWidget(QLabel("Det Batch:"))
        tune_row.addWidget(self.det_batch_spin)
        tune_row.addSpacing(12)
        tune_row.addWidget(QLabel("Emb Batch:"))
        tune_row.addWidget(self.emb_batch_spin)
        tune_row.addStretch()
        form.addRow("Hardware & Hint:", tune_row)

        thresh_row = QHBoxLayout()
        self.det_conf_spin = QDoubleSpinBox()
        self.det_conf_spin.setRange(0.10, 0.95)
        self.det_conf_spin.setSingleStep(0.05)
        self.det_conf_spin.setValue(0.30)

        self.sim_thresh_spin = QDoubleSpinBox()
        self.sim_thresh_spin.setRange(0.50, 0.98)
        self.sim_thresh_spin.setSingleStep(0.02)
        self.sim_thresh_spin.setValue(0.78)

        self.unsorted_thresh_spin = QDoubleSpinBox()
        self.unsorted_thresh_spin.setRange(0.20, 0.95)
        self.unsorted_thresh_spin.setSingleStep(0.05)
        self.unsorted_thresh_spin.setValue(0.52)

        thresh_row.addWidget(QLabel("Detection Conf:"))
        thresh_row.addWidget(self.det_conf_spin)
        thresh_row.addSpacing(12)
        thresh_row.addWidget(QLabel("Cluster Similarity:"))
        thresh_row.addWidget(self.sim_thresh_spin)
        thresh_row.addSpacing(12)
        thresh_row.addWidget(QLabel("Unsorted Floor:"))
        thresh_row.addWidget(self.unsorted_thresh_spin)
        thresh_row.addStretch()
        form.addRow("Thresholds:", thresh_row)

        layout.addWidget(cfg_group)

        # Controls
        ctrl_row = QHBoxLayout()
        self.btn_start_job = QPushButton("Start / Resume Processing")
        self.btn_start_job.setObjectName("PrimaryButton")
        self.btn_start_job.clicked.connect(self._start_job)

        self.btn_cancel_job = QPushButton("Cancel & Save Progress")
        self.btn_cancel_job.setObjectName("DangerButton")
        self.btn_cancel_job.setEnabled(False)
        self.btn_cancel_job.clicked.connect(self._cancel_job)

        ctrl_row.addWidget(self.btn_start_job)
        ctrl_row.addWidget(self.btn_cancel_job)
        ctrl_row.addStretch()
        layout.addLayout(ctrl_row)

        # Progress Card
        prog_card = QFrame()
        prog_card.setObjectName("Card")
        p_layout = QVBoxLayout(prog_card)
        p_layout.setContentsMargins(16, 14, 16, 14)

        self.stage_label = QLabel("Stage: Idle")
        self.stage_label.setObjectName("SectionTitle")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.metrics_label = QLabel("Throughput: -  |  Elapsed: 0s  |  ETA: -  |  Warnings: 0  |  Errors: 0")
        self.metrics_label.setObjectName("MutedLabel")

        p_layout.addWidget(self.stage_label)
        p_layout.addWidget(self.progress_bar)
        p_layout.addWidget(self.metrics_label)
        layout.addWidget(prog_card)

        # Log output
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("Processing logs and stage checkpoints will appear here...")
        layout.addWidget(self.log_view, stretch=1)

        return page

    # ------------------------------------------------------------------ #
    # Page 2: Bike Clusters & Review
    # ------------------------------------------------------------------ #
    def _build_review_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        # Header & Global Review Controls
        top = QHBoxLayout()
        title = QLabel("Bike Cluster Explorer & Review")
        title.setObjectName("PageTitle")
        top.addWidget(title)
        top.addStretch()

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search bike ID, #number, or rider name...")
        self.search_edit.setFixedWidth(250)
        self.search_edit.textChanged.connect(self._populate_cluster_list)
        top.addWidget(self.search_edit)

        self.btn_undo = QPushButton("Undo")
        self.btn_undo.setEnabled(False)
        self.btn_undo.clicked.connect(self._undo_review)
        self.btn_redo = QPushButton("Redo")
        self.btn_redo.setEnabled(False)
        self.btn_redo.clicked.connect(self._redo_review)
        self.btn_reexport = QPushButton("Re-Export Folders & Reports")
        self.btn_reexport.setObjectName("SuccessButton")
        self.btn_reexport.setEnabled(False)
        self.btn_reexport.clicked.connect(self._reexport_outputs)

        top.addWidget(self.btn_undo)
        top.addWidget(self.btn_redo)
        top.addWidget(self.btn_reexport)
        layout.addLayout(top)

        # Splitter: Left clusters list | Right thumbnails & actions
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.addWidget(QLabel("Bike Clusters & Special Groups"))

        self.cluster_list = QListWidget()
        self.cluster_list.currentItemChanged.connect(self._on_cluster_selected)
        left_layout.addWidget(self.cluster_list, stretch=1)

        cluster_btns = QHBoxLayout()
        self.btn_rename_cluster = QPushButton("Rename / Rider")
        self.btn_rename_cluster.clicked.connect(self._rename_current_cluster)
        self.btn_merge_clusters = QPushButton("Merge...")
        self.btn_merge_clusters.clicked.connect(self._merge_clusters_dialog)
        cluster_btns.addWidget(self.btn_rename_cluster)
        cluster_btns.addWidget(self.btn_merge_clusters)
        left_layout.addLayout(cluster_btns)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(8, 0, 0, 0)

        self.cluster_header_label = QLabel("Select a cluster on the left to inspect photos.")
        self.cluster_header_label.setObjectName("SectionTitle")
        right_layout.addWidget(self.cluster_header_label)

        photo_actions = QHBoxLayout()
        self.btn_inspect_photo = QPushButton("Inspect Photo")
        self.btn_inspect_photo.clicked.connect(self._inspect_selected_photo)
        self.btn_move_photos = QPushButton("Move Selected to Cluster...")
        self.btn_move_photos.clicked.connect(self._move_selected_photos)
        self.btn_split_cluster = QPushButton("Split Selected to New Cluster")
        self.btn_split_cluster.clicked.connect(self._split_selected_photos)
        self.btn_unsort_photos = QPushButton("Move Selected to Unsorted")
        self.btn_unsort_photos.clicked.connect(self._move_selected_to_unsorted)

        photo_actions.addWidget(self.btn_inspect_photo)
        photo_actions.addWidget(self.btn_move_photos)
        photo_actions.addWidget(self.btn_split_cluster)
        photo_actions.addWidget(self.btn_unsort_photos)
        photo_actions.addStretch()
        right_layout.addLayout(photo_actions)

        self.thumb_list = QListWidget()
        self.thumb_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.thumb_list.setIconSize(QSize(180, 124))
        self.thumb_list.setGridSize(QSize(208, 178))
        self.thumb_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.thumb_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.thumb_list.setWordWrap(True)
        self.thumb_list.itemDoubleClicked.connect(lambda _: self._inspect_selected_photo())
        right_layout.addWidget(self.thumb_list, stretch=1)

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([320, 760])
        layout.addWidget(splitter, stretch=1)

        return page

    # ------------------------------------------------------------------ #
    # Page 3: Reports & Export
    # ------------------------------------------------------------------ #
    def _build_reports_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(14)

        title = QLabel("Exported Folders & Reports")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        btn_row = QHBoxLayout()
        self.btn_export_now = QPushButton("Export / Re-Export Now")
        self.btn_export_now.setObjectName("PrimaryButton")
        self.btn_export_now.setEnabled(False)
        self.btn_export_now.clicked.connect(self._reexport_outputs)

        self.btn_open_output = QPushButton("Open Latest Export Folder")
        self.btn_open_output.setEnabled(False)
        self.btn_open_output.clicked.connect(self._open_export_folder)

        self.btn_open_csv = QPushButton("Open manifest.csv")
        self.btn_open_csv.setEnabled(False)
        self.btn_open_csv.clicked.connect(self._open_manifest_csv)

        self.btn_open_sheets = QPushButton("Open Contact_Sheets")
        self.btn_open_sheets.setEnabled(False)
        self.btn_open_sheets.clicked.connect(self._open_contact_sheets)

        btn_row.addWidget(self.btn_export_now)
        btn_row.addWidget(self.btn_open_output)
        btn_row.addWidget(self.btn_open_csv)
        btn_row.addWidget(self.btn_open_sheets)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.export_summary_label = QLabel("Run or open a job to inspect export summary and manifest rows.")
        self.export_summary_label.setWordWrap(True)
        layout.addWidget(self.export_summary_label)

        self.manifest_table = QTableWidget(0, 8)
        self.manifest_table.setHorizontalHeaderLabels([
            "Filename",
            "Assigned Cluster",
            "Race #",
            "Det Conf",
            "ID Conf",
            "OCR Conf",
            "Proc Status",
            "Review Status",
        ])
        self.manifest_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.manifest_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.manifest_table, stretch=1)

        return page

    # ------------------------------------------------------------------ #
    # Page 4: Settings & Licenses
    # ------------------------------------------------------------------ #
    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(14)

        title = QLabel("Offline Environment, Models & Commercial Licenses")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        self.settings_details = QPlainTextEdit()
        self.settings_details.setReadOnly(True)
        layout.addWidget(self.settings_details, stretch=1)
        return page

    # ------------------------------------------------------------------ #
    # Environment & Job Helpers
    # ------------------------------------------------------------------ #
    def _refresh_environment_panel(self) -> None:
        hw = get_hardware_info()
        paths = ModelPaths.discover()
        readiness = paths.check_offline_readiness()
        resolved = resolve_device("auto")

        det_ok = "READY" if readiness["detector"]["ready"] else "MISSING"
        emb_ok = "READY" if readiness["embedder"]["ready"] else "MISSING"
        ocr_ok = "READY" if readiness["ocr"]["ready"] else "MISSING"

        summary_html = (
            f"<b>Python:</b> {hw.get('python_version')} | "
            f"<b>PyTorch:</b> {hw.get('torch_version')} | "
            f"<b>CPU Cores:</b> {hw.get('cpu_count')} | "
            f"<b>System RAM:</b> {hw.get('total_ram_gb') or 'N/A'} GB<br>"
            f"<b>CUDA GPU:</b> {hw.get('cuda_device_name') or 'Unavailable (CPU fallback active)'} | "
            f"<b>Active Auto Device:</b> {resolved.upper()}<br><br>"
            f"<b>Local Offline Models:</b><br>"
            f"• Detector (RT-DETR): <code>{readiness['detector']['id_or_path']}</code> — <b>{det_ok}</b><br>"
            f"• Embedder (DINOv2-Small): <code>{readiness['embedder']['id_or_path']}</code> — <b>{emb_ok}</b><br>"
            f"• OCR (EasyOCR): <code>{readiness['ocr']['path']}</code> ({len(readiness['ocr']['weights'])} weight files) — <b>{ocr_ok}</b>"
        )
        self.dash_env_label.setText(summary_html)

        license_text = (
            "TRACKVISION — OFFLINE RUNTIME & LICENSE INFORMATION\n"
            "====================================================\n"
            f"Project / Company: PICKLE IT NETWORK PRIVATE LIMITED\n"
            f"Runtime Offline Flags: HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')}, "
            f"TRANSFORMERS_OFFLINE={os.environ.get('TRANSFORMERS_OFFLINE')}\n"
            f"Detected Hardware: {hw}\n\n"
            "LOCAL MODEL CHECKPOINTS & LICENSES:\n"
            f"1. Object Detector: {readiness['detector']['id_or_path']}\n"
            "   License: Apache License 2.0 (Commercial use permitted)\n"
            f"2. Visual Embedder: {readiness['embedder']['id_or_path']}\n"
            "   License: Apache License 2.0 (Commercial use permitted)\n"
            f"3. OCR Engine: EasyOCR 1.7.2 ({readiness['ocr']['path']})\n"
            "   Framework License: Apache License 2.0\n"
            "   Weights: craft_mlt_25k.pth, english_g2.pth (see README.md for CRAFT attribution notes)\n\n"
            "CORE LIBRARIES:\n"
            "- PySide6 (QtCore, QtGui, QtWidgets only — LGPLv3 dynamic linking; no GPL-only modules used)\n"
            "- PyTorch / TorchVision (BSD-3-Clause / Apache-2.0)\n"
            "- HuggingFace Transformers (Apache-2.0)\n"
            "- FAISS-CPU (MIT)\n"
            "- OpenCV-Python-Headless (Apache-2.0)\n"
            "- Pillow (MIT-CMU)\n"
            "- NumPy / SciPy / scikit-image (BSD-3-Clause)\n"
        )
        self.settings_details.setPlainText(license_text)

    def _browse_input_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Input Race Photos Folder")
        if folder:
            self.input_dir_edit.setText(folder)
            if not self.output_dir_edit.text().strip():
                self.output_dir_edit.setText(str(Path(folder).parent / f"{Path(folder).name}_TrackVision_Job"))

    def _browse_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Output Job Folder")
        if folder:
            self.output_dir_edit.setText(folder)

    def _open_existing_job_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open TrackVision Job Folder")
        if folder:
            self.load_job_directory(Path(folder))
    
    def load_job_directory(self, job_dir: Path) -> None:
        state_file = job_dir / "review_state.json"
        if not state_file.is_file():
            QMessageBox.warning(
                self,
                "Open Job",
                f"No review_state.json found in:\n{job_dir}",
            )
            return
        self.session = ReviewSession.load(state_file)
        self.thumb_cache.clear()
        self.input_dir_edit.setText(self.session.input_dir)
        self.output_dir_edit.setText(self.session.output_dir)
        self._refresh_all_views()
        self.dash_job_label.setText(f"Active Job: {self.session.output_dir}")
        self.switch_page(2)

    # ------------------------------------------------------------------ #
    # Background Pipeline Execution
    # ------------------------------------------------------------------ #
    def _build_pipeline_config(self) -> PipelineConfig:
        bike_hint = self.bike_count_spin.value()
        return PipelineConfig(
            recursive=self.recursive_check.isChecked(),
            device=self.device_combo.currentText(),  # type: ignore[arg-type]
            detection_confidence=float(self.det_conf_spin.value()),
            detection_batch_size=int(self.det_batch_spin.value()),
            embedding_batch_size=int(self.emb_batch_spin.value()),
            ocr_enabled=self.ocr_check.isChecked(),
            expected_bike_count=bike_hint if bike_hint > 0 else None,
            cluster_similarity_threshold=float(self.sim_thresh_spin.value()),
            unsorted_confidence_threshold=float(self.unsorted_thresh_spin.value()),
            copy_mode=self.copy_mode_combo.currentText(),  # type: ignore[arg-type]
            generate_contact_sheets=self.sheets_check.isChecked(),
        )

    def _start_job(self) -> None:
        input_path = Path(self.input_dir_edit.text().strip())
        output_path = Path(self.output_dir_edit.text().strip())
        if not input_path.is_dir():
            QMessageBox.warning(self, "Invalid Input", "Please select a valid input photos folder.")
            return
        if not str(output_path).strip():
            QMessageBox.warning(self, "Invalid Output", "Please specify an output job folder.")
            return

        cfg = self._build_pipeline_config()
        self.log_view.clear()
        self.log_view.appendPlainText(f"Starting TrackVision job on: {input_path}")
        self.log_view.appendPlainText(f"Job folder: {output_path} | Device: {resolve_device(cfg.device)}")
        self.progress_bar.setValue(0)

        self.btn_start_job.setEnabled(False)
        self.btn_cancel_job.setEnabled(True)

        self.worker = PipelineWorker(
            input_dir=input_path,
            output_dir=output_path,
            config=cfg,
        )
        self.worker.progress_changed.connect(self._on_progress)
        self.worker.job_completed.connect(self._on_job_completed)
        self.worker.job_cancelled.connect(self._on_job_cancelled)
        self.worker.job_failed.connect(self._on_job_failed)
        self.worker.start()

    def _cancel_job(self) -> None:
        if self.worker is not None:
            self.worker.request_cancel()
            self.btn_cancel_job.setEnabled(False)
            self.log_view.appendPlainText("Cancellation requested; finishing current item safely...")

    def _on_progress(self, prog: JobProgress) -> None:
        pct = int((prog.completed / max(1, prog.total)) * 100)
        self.stage_label.setText(
            f"Stage {prog.stage_index}/{prog.total_stages}: {prog.stage} — {prog.message}"
        )
        self.progress_bar.setValue(max(0, min(100, pct)))
        eta_txt = f"{prog.eta_seconds:.0f}s" if prog.eta_seconds is not None else "-"
        self.metrics_label.setText(
            f"Throughput: {prog.items_per_second:.2f} items/s  |  "
            f"Elapsed: {prog.elapsed_seconds:.1f}s  |  ETA: {eta_txt}  |  "
            f"Warnings: {prog.warnings}  |  Errors: {prog.errors}"
        )
        self.log_view.appendPlainText(f"[{prog.stage}] {prog.message}")

    def _on_job_completed(self, result: dict[str, Any]) -> None:
        self.btn_start_job.setEnabled(True)
        self.btn_cancel_job.setEnabled(False)
        self.progress_bar.setValue(100)
        self.stage_label.setText("Job Completed Successfully")
        self.log_view.appendPlainText("Job completed. Loading review workspace...")

        review_path = Path(result["review_state_path"])
        self.session = ReviewSession.load(review_path)
        self.thumb_cache.clear()
        self._refresh_all_views()
        self.dash_job_label.setText(f"Active Job: {self.session.output_dir}")
        self.switch_page(2)

    def _on_job_cancelled(self, msg: str) -> None:
        self.btn_start_job.setEnabled(True)
        self.btn_cancel_job.setEnabled(False)
        self.stage_label.setText("Job Cancelled (Progress Saved for Resume)")
        self.log_view.appendPlainText(f"Cancelled: {msg}. Click 'Start / Resume Processing' later to continue.")

    def _on_job_failed(self, err: str) -> None:
        self.btn_start_job.setEnabled(True)
        self.btn_cancel_job.setEnabled(False)
        self.stage_label.setText("Job Failed")
        self.log_view.appendPlainText(f"ERROR: {err}")
        QMessageBox.critical(self, "Processing Failed", err)

    # ------------------------------------------------------------------ #
    # Review Workspace & Refresh Logic
    # ------------------------------------------------------------------ #
    def _latest_export_root(self) -> Path | None:
        """Return the newest fully verified export for the active job.

        New exports use timestamped folders and contain
        Reports/export_status.json, written only after export completion.
        The legacy TrackVision_Output folder is supported for older jobs.
        """
        if self.session is None:
            return None

        job_root = Path(self.session.output_dir)
        candidates: list[tuple[float, Path]] = []

        if job_root.is_dir():
            for folder in job_root.glob("TrackVision_Output*"):
                if not folder.is_dir():
                    continue

                status_file = folder / "Reports" / "export_status.json"
                manifest_file = folder / "Reports" / "manifest.csv"
                if not status_file.is_file() or not manifest_file.is_file():
                    continue

                try:
                    status = json.loads(status_file.read_text(encoding="utf-8"))
                    total = int(status.get("total_images", -1))
                    verified = int(status.get("verified_files", -2))
                    missing_sources = int(status.get("missing_source_files", 0))
                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                    continue

                if status.get("status") != "complete":
                    continue
                if total < 0 or verified != total or missing_sources != 0:
                    continue

                recorded_root = status.get("export_root")
                if recorded_root:
                    try:
                        if Path(recorded_root).resolve() != folder.resolve():
                            continue
                    except OSError:
                        continue

                try:
                    completed_at = status_file.stat().st_mtime
                except OSError:
                    continue
                candidates.append((completed_at, folder))

        if candidates:
            return max(candidates, key=lambda item: item[0])[1]

        # Backward compatibility for exports created before completion markers.
        legacy = job_root / "TrackVision_Output"
        if (legacy / "Reports" / "manifest.csv").is_file():
            return legacy

        return None

    def _refresh_all_views(self) -> None:
        if self.session is None:
            return
        total = len(self.session.images)
        multi = 0
        unsorted = 0
        for img_id in self.session.images:
            folder, cids = self.session.image_routing(img_id)
            if len(cids) >= 2:
                multi += 1
            elif not cids:
                unsorted += 1

        self.kpi_total_images.setText(str(total))
        self.kpi_bike_clusters.setText(str(len(self.session.clusters)))
        self.kpi_multi_bikes.setText(str(multi))
        self.kpi_unsorted.setText(str(unsorted))

        self.btn_dash_review.setEnabled(True)
        self.btn_reexport.setEnabled(True)
        self.btn_export_now.setEnabled(True)
        self.btn_undo.setEnabled(self.session.can_undo)
        self.btn_redo.setEnabled(self.session.can_redo)

        out_root = self._latest_export_root()
        self.btn_open_output.setEnabled(out_root is not None)
        self.btn_open_csv.setEnabled(
            out_root is not None and (out_root / "Reports" / "manifest.csv").is_file()
        )
        self.btn_open_sheets.setEnabled(
            out_root is not None and (out_root / "Contact_Sheets").is_dir()
        )

        self._populate_cluster_list()
        self._populate_reports_table()

    def _images_for_cluster_view(self, key: str) -> list[str]:
        if self.session is None:
            return []
        if key == "__MULTI__":
            return sorted(
                img_id
                for img_id in self.session.images
                if len(self.session.image_routing(img_id)[1]) >= 2
            )
        if key == "__UNSORTED__":
            return sorted(
                img_id
                for img_id in self.session.images
                if len(self.session.image_routing(img_id)[1]) == 0
            )
        # Specific bike cluster: show every image containing an entity in that cluster
        return sorted(
            {
                ent.image_id
                for ent in self.session.entities.values()
                if ent.cluster_id == key
            }
        )

    def _populate_cluster_list(self) -> None:
        if self.session is None:
            return
        query = self.search_edit.text().strip().lower()
        prev_key = self._current_cluster_key
        self.cluster_list.clear()

        for cid in sorted(self.session.clusters.keys()):
            cluster = self.session.clusters[cid]
            haystack = f"{cluster.cluster_id} {cluster.display_name} {cluster.race_number or ''} {cluster.rider_name or ''}".lower()
            if query and query not in haystack:
                continue
            img_ids = self._images_for_cluster_view(cid)
            item = QListWidgetItem(
                f"{cluster.display_name}  ({len(img_ids)} photos • {cluster.mean_confidence:.0%})"
            )
            item.setData(Qt.ItemDataRole.UserRole, cid)
            self.cluster_list.addItem(item)

        multi_ids = self._images_for_cluster_view("__MULTI__")
        if not query or "multi" in query:
            m_item = QListWidgetItem(f"Multiple Bikes  ({len(multi_ids)} photos)")
            m_item.setData(Qt.ItemDataRole.UserRole, "__MULTI__")
            self.cluster_list.addItem(m_item)

        unsorted_ids = self._images_for_cluster_view("__UNSORTED__")
        if not query or "unsorted" in query:
            u_item = QListWidgetItem(f"Unsorted  ({len(unsorted_ids)} photos)")
            u_item.setData(Qt.ItemDataRole.UserRole, "__UNSORTED__")
            self.cluster_list.addItem(u_item)

        # Restore selection or select first
        selected_row = 0
        for row in range(self.cluster_list.count()):
            if self.cluster_list.item(row).data(Qt.ItemDataRole.UserRole) == prev_key:
                selected_row = row
                break
        if self.cluster_list.count() > 0:
            self.cluster_list.setCurrentRow(selected_row)
        else:
            self.thumb_list.clear()
            self.cluster_header_label.setText("No matching clusters.")

    def _on_cluster_selected(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        self.thumb_list.clear()
        if self.session is None or current is None:
            self._current_cluster_key = None
            return
        key = str(current.data(Qt.ItemDataRole.UserRole))
        self._current_cluster_key = key

        is_real_cluster = key not in ("__MULTI__", "__UNSORTED__") and key in self.session.clusters
        self.btn_rename_cluster.setEnabled(is_real_cluster)
        self.btn_split_cluster.setEnabled(is_real_cluster)

        if is_real_cluster:
            c = self.session.clusters[key]
            self.cluster_header_label.setText(
                f"{c.display_name}  |  Folder: {c.folder_name}  |  Mean Confidence: {c.mean_confidence:.1%}"
            )
        elif key == "__MULTI__":
            self.cluster_header_label.setText("Multiple Bikes — Photos containing 2 or more identified motorcycles")
        else:
            self.cluster_header_label.setText("Unsorted — Low-confidence, non-track, or manually unassigned photos")

        img_ids = self._images_for_cluster_view(key)
        input_root = Path(self.session.input_dir)
        for img_id in img_ids:
            img = self.session.images[img_id]
            abs_path = input_root / Path(img.relative_path)
            ents = self.session.entities_for_image(img_id)
            best_conf = max((e.identification_confidence for e in ents), default=0.0)
            nums = [e.ocr_number for e in ents if e.ocr_number]
            num_badge = f"#{','.join(dict.fromkeys(nums))} " if nums else ""
            manual_tag = " [edited]" if img.review_status == "manual" else ""
            caption = f"{img.filename}\n{num_badge}{best_conf:.0%}{manual_tag}"

            item = QListWidgetItem(caption)
            item.setData(Qt.ItemDataRole.UserRole, img_id)
            item.setIcon(self.thumb_cache.get_icon(abs_path))
            self.thumb_list.addItem(item)

    def _selected_image_ids(self) -> list[str]:
        return [
            str(item.data(Qt.ItemDataRole.UserRole))
            for item in self.thumb_list.selectedItems()
        ]

    def _inspect_selected_photo(self) -> None:
        if self.session is None:
            return
        ids = self._selected_image_ids()
        if not ids:
            return
        dlg = ImageInspectorDialog(self.session, ids[0], parent=self)
        dlg.exec()
        if dlg.modified:
            self._refresh_all_views()

    def _rename_current_cluster(self) -> None:
        if self.session is None or self._current_cluster_key not in self.session.clusters:
            return
        cluster = self.session.clusters[self._current_cluster_key]
        dlg = RenameClusterDialog(cluster, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.session.rename_cluster(
                cluster.cluster_id,
                rider_name=dlg.rider_edit.text(),
                race_number=dlg.number_edit.text(),
                display_name=dlg.display_edit.text(),
            )
            self._refresh_all_views()

    def _merge_clusters_dialog(self) -> None:
        if self.session is None or len(self.session.clusters) < 2:
            QMessageBox.information(self, "Merge Clusters", "At least two clusters are required to merge.")
            return
        clusters = sorted(self.session.clusters.values(), key=lambda c: c.cluster_id)
        current_cid = self._current_cluster_key if self._current_cluster_key in self.session.clusters else None
        dlg = MergeClustersDialog(clusters, current_cid, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            target = dlg.target_cluster_id()
            sources = dlg.selected_cluster_ids()
            self.session.merge_clusters(sources, target)
            self._current_cluster_key = target
            self._refresh_all_views()

    def _move_selected_photos(self) -> None:
        if self.session is None:
            return
        img_ids = self._selected_image_ids()
        if not img_ids:
            QMessageBox.information(self, "Move Photos", "Select one or more photos first.")
            return
        clusters = sorted(self.session.clusters.values(), key=lambda c: c.cluster_id)
        exclude = self._current_cluster_key if self._current_cluster_key in self.session.clusters else None
        dlg = MoveToClusterDialog(clusters, exclude_cluster_id=exclude, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            target_cid, new_name = dlg.selected_target()
            if target_cid is None:
                self.session.create_cluster_for_images(img_ids, display_name=new_name)
            elif self._current_cluster_key in self.session.clusters:
                # Move only entities belonging to the current cluster when moving out of a specific bike view
                eids = [
                    e.entity_id
                    for img_id in img_ids
                    for e in self.session.entities_for_image(img_id)
                    if e.cluster_id == self._current_cluster_key
                ]
                if eids:
                    self.session.move_entities(eids, target_cid)
                else:
                    self.session.move_images(img_ids, target_cid)
            else:
                self.session.move_images(img_ids, target_cid)
            self._refresh_all_views()

    def _split_selected_photos(self) -> None:
        if self.session is None or self._current_cluster_key not in self.session.clusters:
            return
        img_ids = set(self._selected_image_ids())
        if not img_ids:
            QMessageBox.information(self, "Split Cluster", "Select one or more photos to split into a new cluster.")
            return
        eids = [
            e.entity_id
            for e in self.session.entities_for_cluster(self._current_cluster_key)
            if e.image_id in img_ids
        ]
        try:
            new_cid = self.session.split_cluster(self._current_cluster_key, eids)
            self._current_cluster_key = new_cid
            self._refresh_all_views()
        except ValueError as exc:
            QMessageBox.warning(self, "Split Cluster", str(exc))

    def _move_selected_to_unsorted(self) -> None:
        if self.session is None:
            return
        img_ids = self._selected_image_ids()
        if not img_ids:
            QMessageBox.information(self, "Move to Unsorted", "Select one or more photos first.")
            return
        if self._current_cluster_key in self.session.clusters:
            eids = [
                e.entity_id
                for img_id in img_ids
                for e in self.session.entities_for_image(img_id)
                if e.cluster_id == self._current_cluster_key
            ]
            self.session.move_entities(eids, None)
        else:
            self.session.move_images(img_ids, None)
        self._refresh_all_views()

    def _undo_review(self) -> None:
        if self.session is not None and self.session.undo():
            self._refresh_all_views()

    def _redo_review(self) -> None:
        if self.session is not None and self.session.redo():
            self._refresh_all_views()

    def _reexport_outputs(self) -> None:
        if self.session is None:
            return

        try:
            summary = export_outputs(
                self.session,
                copy_mode=self.copy_mode_combo.currentText(),
                generate_contact_sheets=self.sheets_check.isChecked(),
            )
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Export Failed",
                f"TrackVision could not complete the export.\n\n{exc}",
            )
            return

        self.last_export = summary
        self._refresh_all_views()
        QMessageBox.information(
            self,
            "Export Complete",
            f"Exported {summary.total_images} images into:\n{summary.export_root}\n\n"
            f"Bike folders: {summary.bike_folder_count}\n"
            f"Multiple_Bikes: {summary.multiple_bikes_images}\n"
            f"Unsorted: {summary.unsorted_images}\n"
            f"Contact Sheets: {summary.contact_sheets_generated}",
        )

    def _populate_reports_table(self) -> None:
        if self.session is None:
            return
        out_root = self._latest_export_root()
        display_root = str(out_root) if out_root is not None else "No completed export found yet"
        self.export_summary_label.setText(
            f"<b>Output Directory:</b> {display_root}<br>"
            f"<b>Images:</b> {len(self.session.images)} | "
            f"<b>Bike Clusters:</b> {len(self.session.clusters)}"
        )

        ordered = sorted(self.session.images.values(), key=lambda i: i.relative_path.lower())
        self.manifest_table.setRowCount(len(ordered))
        for row_idx, img in enumerate(ordered):
            folder, _ = self.session.image_routing(img.image_id)
            ents = self.session.entities_for_image(img.image_id)
            det_c = max((e.detection_confidence for e in ents), default=0.0)
            id_c = max((e.identification_confidence for e in ents), default=0.0)
            ocr_c = max((e.ocr_confidence for e in ents), default=0.0)
            nums = ",".join(dict.fromkeys(e.ocr_number for e in ents if e.ocr_number)) or "-"

            vals = [
                img.relative_path,
                folder,
                nums,
                f"{det_c:.2f}",
                f"{id_c:.2f}",
                f"{ocr_c:.2f}",
                img.processing_status,
                img.review_status,
            ]
            for col_idx, txt in enumerate(vals):
                self.manifest_table.setItem(row_idx, col_idx, QTableWidgetItem(txt))

    def _open_export_folder(self) -> None:
        target = self._latest_export_root()
        if target is not None and target.is_dir():
            os.startfile(str(target))  # type: ignore[attr-defined]

    def _open_manifest_csv(self) -> None:
        root = self._latest_export_root()
        if root is None:
            return
        target = root / "Reports" / "manifest.csv"
        if target.is_file():
            os.startfile(str(target))  # type: ignore[attr-defined]

    def _open_contact_sheets(self) -> None:
        root = self._latest_export_root()
        if root is None:
            return
        target = root / "Contact_Sheets"
        if target.is_dir():
            os.startfile(str(target))  # type: ignore[attr-defined]


def launch_gui(initial_job_dir: str | Path | None = None) -> int:
    """Create the Qt application and display TrackVisionMainWindow."""
    enforce_offline_env()
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(DARK_QSS + "\n" + DROPDOWN_QSS)
    win = TrackVisionMainWindow(initial_job_dir=initial_job_dir)
    win.show()
    return app.exec()
