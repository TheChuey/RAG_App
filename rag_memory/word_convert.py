"""Convert one old-format Word file (.doc) to .docx with Microsoft Word.

Run as ``python -m rag_memory.word_convert <source.doc> <target.docx>``. The indexer starts it in
its own process with a time limit, so a stuck Word never blocks a scan. A private, hidden Word
instance is used, so Word windows the user has open are never touched.
"""

from __future__ import annotations

import sys
from pathlib import Path

WD_FORMAT_DOCX = 16  # wdFormatXMLDocument
WD_DO_NOT_SAVE = 0


def convert(source: Path, target: Path) -> None:
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    word = None
    try:
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        document = word.Documents.Open(
            str(source.resolve()),
            ConfirmConversions=False,
            ReadOnly=True,
            AddToRecentFiles=False,
            # A wrong password makes a protected file fail at once instead of showing a prompt.
            PasswordDocument="rag-memory-no-password",
            Visible=False,
        )
        try:
            document.SaveAs2(str(target.resolve()), FileFormat=WD_FORMAT_DOCX)
        finally:
            document.Close(WD_DO_NOT_SAVE)
    finally:
        if word is not None:
            word.Quit(WD_DO_NOT_SAVE)
        pythoncom.CoUninitialize()


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m rag_memory.word_convert <source.doc> <target.docx>", file=sys.stderr)
        return 2
    try:
        convert(Path(argv[0]), Path(argv[1]))
    except Exception as exc:  # Reported to the indexer through stderr and the exit code.
        message = getattr(exc, "excepinfo", None)
        detail = message[2] if isinstance(message, tuple) and len(message) > 2 and message[2] else str(exc)
        print(f"{type(exc).__name__}: {detail}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
