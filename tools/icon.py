"""Render the vector application mark at native Windows icon sizes."""

import struct
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer


def render(size):
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    QSvgRenderer("assets/mark.svg").render(painter)
    painter.end()
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    if not image.save(buf, "PNG"):
        raise RuntimeError("Could not render application icon")
    return bytes(buf.data())


if __name__ == "__main__":
    sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    images = [render(size) for size in sizes]
    offset = 6 + len(sizes) * 16
    with Path("assets/RyanTranslator.ico").open("wb") as stream:
        stream.write(struct.pack("<HHH", 0, 1, len(images)))
        for size, image in zip(sizes, images, strict=True):
            stream.write(
                struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(image), offset)
            )
            offset += len(image)
        stream.write(b"".join(images))
