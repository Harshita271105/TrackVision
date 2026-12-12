"""Interactive dialogs for cluster review, renaming, merging, and photo inspection."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from src.gui.worker import load_qpixmap
from src.review.store import ClusterState, ReviewSession


class RenameClusterDialog(QDialog):
    """Dialog to rename a bike cluster with optional rider name and race number."""

    def __init__(self, cluster: ClusterState, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Rename {cluster.cluster_id}")
        self.setMinimumWidth(380)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.rider_edit = QLineEdit(cluster.rider_name or "")
        self.rider_edit.setPlaceholderText("e.g. Rossi / Team Alpha")
        self.number_edit = QLineEdit(cluster.race_number or "")
        self.number_edit.setPlaceholderText("e.g. 46")
        self.display_edit = QLineEdit(cluster.display_name)

        form.addRow("Rider / Team Name:", self.rider_edit)
        form.addRow("Race Number (#):", self.number_edit)
        form.addRow("Display Label (optional):", self.display_edit)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class MoveToClusterDialog(QDialog):
    """Select a destination bike cluster (or create a new one) for selected photos."""

    def __init__(
        self,
        clusters: list[ClusterState],
        *,
        exclude_cluster_id: str | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Move Selected Photos")
        self.setMinimumWidth(380)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Choose target cluster:"))

        self.combo = QComboBox()
        for c in clusters:
            if c.cluster_id != exclude_cluster_id:
                self.combo.addItem(f"{c.display_name}  [{c.folder_name}]", c.cluster_id)
        self.combo.addItem("+ Create New Bike Cluster...", "__NEW__")
        layout.addWidget(self.combo)

        self.new_name_edit = QLineEdit()
        self.new_name_edit.setPlaceholderText("New cluster name (optional)")
        self.new_name_edit.setEnabled(self.combo.currentData() == "__NEW__")
        layout.addWidget(self.new_name_edit)

        self.combo.currentIndexChanged.connect(
            lambda: self.new_name_edit.setEnabled(self.combo.currentData() == "__NEW__")
        )

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selected_target(self) -> tuple[str | None, str | None]:
        data = self.combo.currentData()
        if data == "__NEW__":
            return None, self.new_name_edit.text().strip() or None
        return str(data), None


class MergeClustersDialog(QDialog):
    """Pick 2+ clusters to merge into a chosen target cluster."""

    def __init__(self, clusters: list[ClusterState], current_id: str | None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Merge Bike Clusters")
        self.setMinimumSize(440, 400)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select source clusters to merge:"))

        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        for c in clusters:
            item = QListWidgetItem(f"{c.display_name} ({c.folder_name})")
            item.setData(Qt.ItemDataRole.UserRole, c.cluster_id)
            self.list_widget.addItem(item)
            if c.cluster_id == current_id:
                item.setSelected(True)
        layout.addWidget(self.list_widget)

        layout.addWidget(QLabel("Keep target cluster identity:"))
        self.target_combo = QComboBox()
        for c in clusters:
            self.target_combo.addItem(f"{c.display_name} ({c.folder_name})", c.cluster_id)
        if current_id:
            idx = self.target_combo.findData(current_id)
            if idx >= 0:
                self.target_combo.setCurrentIndex(idx)
        layout.addWidget(self.target_combo)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _validate_and_accept(self) -> None:
        selected = self.selected_cluster_ids()
        if len(selected) < 2:
            QMessageBox.warning(self, "Merge Clusters", "Select at least two clusters to merge.")
            return
        self.accept()

    def selected_cluster_ids(self) -> list[str]:
        return [
            str(item.data(Qt.ItemDataRole.UserRole))
            for item in self.list_widget.selectedItems()
        ]

    def target_cluster_id(self) -> str:
        return str(self.target_combo.currentData())


class ImageInspectorDialog(QDialog):
    """Full-image preview with AI box overlays, confidence breakdown, and quick reassignment."""

    def __init__(
        self,
        session: ReviewSession,
        image_id: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.session = session
        self.image_id = image_id
        self.modified = False

        img = session.images[image_id]
        self.abs_path = Path(session.input_dir) / Path(img.relative_path)
        self.setWindowTitle(f"Inspect Photo — {img.filename}")
        self.resize(980, 720)

        root = QVBoxLayout(self)

        top_bar = QHBoxLayout()
        self.overlay_check = QCheckBox("Show Detection & OCR Overlay")
        self.overlay_check.setChecked(True)
        self.overlay_check.toggled.connect(self._refresh_image)
        top_bar.addWidget(self.overlay_check)
        top_bar.addStretch()

        open_btn = QPushButton("Open in Explorer")
        open_btn.clicked.connect(self._open_in_explorer)
        top_bar.addWidget(open_btn)
        root.addLayout(top_bar)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumHeight(440)
        root.addWidget(self.image_label, stretch=1)

        self.meta_label = QLabel()
        self.meta_label.setWordWrap(True)
        root.addWidget(self.meta_label)

        actions = QHBoxLayout()
        move_btn = QPushButton("Move to Cluster...")
        move_btn.clicked.connect(self._move_image)
        unsort_btn = QPushButton("Move to Unsorted")
        unsort_btn.clicked.connect(self._move_unsorted)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        actions.addWidget(move_btn)
        actions.addWidget(unsort_btn)
        actions.addStretch()
        actions.addWidget(close_btn)
        root.addLayout(actions)

        self._refresh_image()
        self._refresh_meta()

    def _refresh_image(self) -> None:
        ents = self.session.entities_for_image(self.image_id) if self.overlay_check.isChecked() else None
        pix = load_qpixmap(self.abs_path, max_width=920, max_height=500, entities=ents)
        self.image_label.setPixmap(pix)

    def _refresh_meta(self) -> None:
        img = self.session.images[self.image_id]
        folder, assigned = self.session.image_routing(self.image_id)
        ents = self.session.entities_for_image(self.image_id)
        lines = [
            f"<b>File:</b> {img.relative_path}  |  <b>Status:</b> {img.processing_status}  |  <b>Review:</b> {img.review_status}",
            f"<b>Destination Folder:</b> {folder}  |  <b>Assigned Clusters:</b> {', '.join(assigned) or 'None (Unsorted)'}",
        ]
        for idx, e in enumerate(ents, start=1):
            lines.append(
                f"• Bike #{idx}: Cluster={e.cluster_id or 'Unsorted'} | "
                f"Det={e.detection_confidence:.2f} | "
                f"OCR={e.ocr_number or '-'} ({e.ocr_confidence:.2f}) | "
                f"ID Conf={e.identification_confidence:.2f} ({e.reason})"
            )
        if img.error:
            lines.append(f"<b>Error:</b> {img.error}")
        self.meta_label.setText("<br>".join(lines))

    def _open_in_explorer(self) -> None:
        if self.abs_path.exists():
            subprocess.Popen(["explorer", "/select,", str(self.abs_path)])

    def _move_image(self) -> None:
        clusters = sorted(self.session.clusters.values(), key=lambda c: c.cluster_id)
        dlg = MoveToClusterDialog(clusters, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            target_id, new_name = dlg.selected_target()
            if target_id is None:
                self.session.create_cluster_for_images([self.image_id], display_name=new_name)
            else:
                self.session.move_images([self.image_id], target_id)
            self.modified = True
            self._refresh_image()
            self._refresh_meta()

    def _move_unsorted(self) -> None:
        self.session.move_images([self.image_id], None)
        self.modified = True
        self._refresh_image()
        self._refresh_meta()
