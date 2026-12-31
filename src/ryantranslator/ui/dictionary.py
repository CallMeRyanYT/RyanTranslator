from PySide6.QtCore import QObject
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QLineEdit, QTableWidget, QTableWidgetItem

from .widgets import button, card, label, page, row


class Dictionary(QObject):
    def __init__(self, stack, dashboard):
        super().__init__(dashboard)
        self.studio = dashboard.studio
        self.slang = self.glossary = dashboard.pool.glossary
        panel = card(page(stack, False), 1)
        self.count = label("", "chip")
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search in Russian or English")
        self.search.setClearButtonEnabled(True)
        panel.addLayout(
            row(
                button("Slang", lambda: self._switch(False)),
                button("Friend names", lambda: self._switch(True)),
                self.count,
                None,
                self.search,
            )
        )
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Russian phrase", "Meaning in English"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setShowGrid(False)
        panel.addWidget(self.table, 1)
        self.term = QLineEdit()
        self.term.setPlaceholderText("Term or inside joke")
        self.term.setMaxLength(80)
        self.meaning = QLineEdit()
        self.meaning.setMaxLength(200)
        self.meaning.setPlaceholderText("Meaning or preferred translation")
        self.remove = button("Delete", lambda: self._save(True), "trash", "quiet")
        panel.addLayout(
            row(
                self.term,
                self.meaning,
                self.remove,
                button("Save entry", lambda: self._save(False), "", "primary"),
            )
        )
        self.note = label(
            "Select a row to edit it. Only matching terms are sent to the translator. Changes apply live.",
            "sub",
            True,
        )
        panel.addWidget(self.note)
        self.table.itemSelectionChanged.connect(self._select)
        self.search.textChanged.connect(self._filter)
        self.term.textChanged.connect(
            lambda: self.remove.setEnabled(
                self.term.text().casefold().strip() in {k.casefold() for k in self.glossary.words}
            )
        )
        self.remove.setEnabled(False)
        self._filter()

    def _switch(self, names):
        self.glossary = self.studio.service.names if names else self.slang
        headers = (
            ["English name", "Russian pronunciation"]
            if names
            else ["Russian phrase", "Meaning in English"]
        )
        self.table.setHorizontalHeaderLabels(headers)
        self.term.setPlaceholderText(headers[0])
        self.meaning.setPlaceholderText(headers[1])
        self.term.clear()
        self.meaning.clear()
        self.search.clear()
        self.note.setText(
            "Names apply to outgoing speech and incoming subtitles."
            if names
            else "Select a row to edit it."
        )
        self._filter()

    def _filter(self):
        query = self.search.text().casefold().strip()
        rows = sorted(
            (k, v)
            for k, v in self.glossary.words.items()
            if query in k.casefold() or query in v.casefold()
        )
        self.table.clearSelection()
        self.table.setRowCount(len(rows))
        self.count.setText(f"{len(rows)} terms")
        for i, values in enumerate(rows):
            for j, text in enumerate(values):
                self.table.setItem(i, j, QTableWidgetItem(text))

    def _select(self):
        values = self.table.selectedItems()
        if len(values) == 2:
            self.term.setText(values[0].text())
            self.meaning.setText(values[1].text())

    def _save(self, remove):
        try:
            if not remove and not self.meaning.text().strip():
                raise ValueError("Complete both fields.")
            self.glossary.edit(self.term.text(), None if remove else self.meaning.text())
            if self.glossary is not self.slang:
                self.studio.schedule()
            self.note.setText("Entry deleted." if remove else "Saved. This change is live.")
            self.term.clear()
            self.meaning.clear()
            self._filter()
        except (ValueError, OSError) as exc:
            self.note.setText(str(exc))
