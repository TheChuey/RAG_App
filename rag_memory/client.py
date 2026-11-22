"""Small synchronous REST client for one RAG-Memory daemon (used by the manager GUI and tests).

Errors come back as ``RagApiError`` with the HTTP status, the daemon's message and the
original exception class name from the ``X-Rag-Error`` header.
"""

from __future__ import annotations

from typing import Any

import httpx


class RagApiError(RuntimeError):
    def __init__(self, status: int, message: str, error_type: str = ""):
        super().__init__(message)
        self.status = status
        self.error_type = error_type


class RagClient:
    def __init__(self, base_url: str, token: str = "", timeout: float = 120.0, transport: httpx.BaseTransport | None = None):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, headers=headers, timeout=timeout, transport=transport)

    def close(self) -> None:
        self._http.close()

    def request(self, method: str, path: str, **kwargs) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise RagApiError(0, f"RAG-Memory is not reachable at {self.base_url}: {exc}", "ConnectionError") from exc
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise RagApiError(response.status_code, str(detail), response.headers.get("X-Rag-Error", ""))
        return response.json() if response.content else None

    # --- identity -----------------------------------------------------------------
    def health(self) -> dict:
        return self.request("GET", "/health")

    def shutdown(self) -> dict:
        return self.request("POST", "/api/rag/shutdown")

    # --- sources --------------------------------------------------------------------
    def bases(self) -> list[dict]:
        return self.request("GET", "/api/rag/bases")["bases"]

    def add_base(self, name: str, path: str) -> dict:
        return self.request("POST", "/api/rag/bases", json={"name": name, "path": path})

    def rename_base(self, base_id: str, name: str) -> dict:
        return self.request("PUT", f"/api/rag/bases/{base_id}", json={"name": name})

    def delete_base(self, base_id: str) -> dict:
        return self.request("DELETE", f"/api/rag/bases/{base_id}")

    def select_base(self, base_id: str) -> dict:
        return self.request("PUT", f"/api/rag/bases/{base_id}/select")

    def archive_base(self, base_id: str) -> dict:
        return self.request("POST", f"/api/rag/bases/{base_id}/archive")

    def restore_base(self, base_id: str) -> dict:
        return self.request("POST", f"/api/rag/bases/{base_id}/restore")

    def open_folder(self, base_id: str) -> dict:
        return self.request("POST", f"/api/rag/bases/{base_id}/open-folder")

    # --- documents --------------------------------------------------------------------
    def documents(self, base_id: str | None = None) -> list[dict]:
        return self.request("GET", "/api/rag/documents/list", params=_params(base_id=base_id))["documents"]

    def coverage(self, base_id: str | None = None) -> dict:
        """Every file in the source folder beside the index, with a status and reason per file."""
        return self.request("GET", "/api/rag/coverage", params=_params(base_id=base_id))

    def read_document(self, path: str, base_id: str | None = None, include_embeddings: bool = False) -> dict:
        params = _params(path=path, base_id=base_id, include_embeddings=str(include_embeddings).lower())
        return self.request("GET", "/api/rag/documents/read", params=params)

    def delete_document(self, path: str, base_id: str | None = None) -> dict:
        return self.request("POST", "/api/rag/documents/delete", json={"path": path, "base_id": base_id or ""})

    def add_text(self, title: str, text: str, base_id: str | None = None) -> dict:
        return self.request("POST", "/api/rag/documents", json={"title": title, "text": text, "base_id": base_id or ""})

    def search(self, query: str, top_k: int = 5, base_id: str | None = None, document_path: str = "") -> dict:
        return self.request("POST", "/api/rag/search", json={
            "query": query, "top_k": top_k, "base_id": base_id or "", "document_path": document_path,
        })

    # --- scanning ---------------------------------------------------------------------
    def scan(self) -> dict:
        return self.request("GET", "/api/rag/scan")

    def reindex(self, base_id: str | None = None, force: bool = False) -> dict:
        return self.request("POST", "/api/rag/reindex", params=_params(base_id=base_id, force=str(force).lower()))

    def pause(self) -> dict:
        return self.request("POST", "/api/rag/scan/pause")

    def stop(self) -> dict:
        return self.request("POST", "/api/rag/scan/stop")

    def resume(self) -> dict:
        return self.request("POST", "/api/rag/scan/resume")

    def decide(self, decision: str) -> dict:
        return self.request("POST", "/api/rag/scan/decision", json={"decision": decision})

    def schedule(self, resume_at: str) -> dict:
        return self.request("POST", "/api/rag/scan/schedule", json={"resume_at": resume_at})

    def clear_index(self, base_id: str | None = None) -> dict:
        return self.request("DELETE", "/api/rag/index", params=_params(base_id=base_id))


def _params(**values) -> dict:
    return {key: value for key, value in values.items() if value not in (None, "")}
