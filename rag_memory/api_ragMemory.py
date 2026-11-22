"""REST doorway: the ``/api/rag/*`` routes over the daemon's RagMemoryService.

The route set and payloads are the ones Novous has always used, so any client that
spoke to Novous's former in-process routes works unchanged against the daemon. Every
error response carries an ``X-Rag-Error`` header naming the original exception class
(``ValueError``, ``FileNotFoundError``, ``RuntimeError``, ...) so remote callers can
re-raise exactly what an in-process call would have raised.
"""

from typing import Any

from fastapi import APIRouter, HTTPException

from rag_memory.logic_ragMemory import RagMemoryService

router = APIRouter()
_service: RagMemoryService | None = None


def bind_service(service: RagMemoryService | None) -> None:
    """Make ``service`` the one every route (and the MCP tools) use."""
    global _service
    _service = service


def get_service() -> RagMemoryService:
    if _service is None:
        raise RuntimeError("No RAG service is bound; start it with rag_memory.daemon.")
    return _service


def _fail(status: int, exc: BaseException) -> HTTPException:
    message = str(exc)
    if isinstance(exc, KeyError) and exc.args:
        message = str(exc.args[0])
    return HTTPException(status_code=status, detail=message, headers={"X-Rag-Error": type(exc).__name__})


@router.get("/api/rag/config")
def api_get_rag_config():
    try:
        return get_service().get_rag_status()
    except ValueError as exc:
        raise _fail(404, exc) from exc


@router.get("/api/rag/documents")
def api_list_rag_documents(base_id: str | None = None):
    try:
        return get_service().get_rag_overview(base_id)
    except ValueError as exc:
        raise _fail(404, exc) from exc


@router.get("/api/rag/documents/list")
def api_list_rag_document_records(base_id: str | None = None):
    """Plain document records (``list_documents``), without the overview wrapper."""
    try:
        return {"documents": get_service().list_documents(base_id)}
    except ValueError as exc:
        raise _fail(404, exc) from exc


@router.get("/api/rag/coverage")
def api_rag_folder_coverage(base_id: str | None = None):
    """Every file in the source folder beside the index: indexed, or missed and why."""
    try:
        return get_service().get_folder_coverage(base_id)
    except ValueError as exc:
        raise _fail(404, exc) from exc


@router.get("/api/rag/documents/read")
def api_read_rag_document(path: str, base_id: str | None = None, include_embeddings: bool = True):
    """Indexed metadata plus ``chunks_data`` of one document."""
    try:
        document = get_service().get_document(path, base_id)
    except FileNotFoundError as exc:
        raise _fail(404, exc) from exc
    except ValueError as exc:
        raise _fail(404, exc) from exc
    if not include_embeddings:
        for chunk in document.get("chunks_data", []):
            chunk.pop("embedding", None)
    return document


@router.post("/api/rag/search")
def api_search_rag(payload: dict):
    """Semantic search in one source; ``document_path`` limits it to that absolute file."""
    try:
        return get_service().search_knowledge_base(
            str(payload.get("query", "")),
            int(payload.get("top_k", 5)),
            str(payload.get("document_path") or ""),
            str(payload.get("base_id") or "") or None,
        )
    except FileNotFoundError as exc:
        raise _fail(404, exc) from exc
    except (ValueError, TypeError) as exc:
        raise _fail(400, exc) from exc
    except RuntimeError as exc:
        raise _fail(502, exc) from exc
    except Exception as exc:
        raise _fail(502, exc) from exc


@router.get("/api/rag/bases")
def api_list_rag_bases():
    return {"bases": get_service().list_rag_bases()}


@router.get("/api/rag/selected")
def api_selected_rag_base() -> dict[str, Any]:
    try:
        return {"base_id": get_service().config.selected_knowledge_base_id()}
    except ValueError as exc:
        raise _fail(404, exc) from exc


@router.post("/api/rag/bases/{base_id}/open-folder")
def api_open_rag_base_folder(base_id: str):
    try:
        return get_service().open_rag_base_folder(base_id)
    except (ValueError, FileNotFoundError) as exc:
        raise _fail(404, exc) from exc
    except RuntimeError as exc:
        raise _fail(501, exc) from exc


@router.post("/api/rag/bases")
def api_add_rag_base(payload: dict):
    try:
        return get_service().add_rag_base(
            str(payload.get("name", "")),
            str(payload.get("path", "")),
        )
    except ValueError as exc:
        raise _fail(400, exc) from exc


@router.put("/api/rag/bases/{base_id}")
def api_rename_rag_base(base_id: str, payload: dict):
    try:
        return get_service().rename_rag_base(base_id, str(payload.get("name", "")))
    except ValueError as exc:
        raise _fail(400, exc) from exc


@router.delete("/api/rag/bases/{base_id}")
def api_delete_rag_base(base_id: str):
    try:
        return get_service().delete_rag_base(base_id)
    except ValueError as exc:
        raise _fail(404, exc) from exc
    except RuntimeError as exc:
        raise _fail(409, exc) from exc


@router.put("/api/rag/bases/{base_id}/select")
def api_select_rag_base(base_id: str):
    try:
        return get_service().select_rag_base(base_id)
    except ValueError as exc:
        raise _fail(404, exc) from exc


@router.post("/api/rag/bases/{base_id}/archive")
def api_archive_rag_base(base_id: str):
    try:
        return get_service().archive_rag_base(base_id)
    except ValueError as exc:
        raise _fail(400, exc) from exc
    except RuntimeError as exc:
        raise _fail(409, exc) from exc


@router.post("/api/rag/bases/{base_id}/restore")
def api_restore_rag_base(base_id: str):
    try:
        return get_service().restore_rag_base(base_id)
    except ValueError as exc:
        raise _fail(404, exc) from exc


@router.post("/api/rag/documents")
def api_add_rag_text(payload: dict):
    try:
        return get_service().add_text_document(
            str(payload.get("title", "")),
            str(payload.get("text", "")),
            str(payload.get("base_id") or "") or None,
        )
    except ValueError as exc:
        raise _fail(400, exc) from exc
    except RuntimeError as exc:
        raise _fail(502, exc) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Embedding failed: {exc}", headers={"X-Rag-Error": "RuntimeError"}
        ) from exc


@router.post("/api/rag/documents/delete")
def api_delete_rag_document(payload: dict):
    try:
        return get_service().delete_document(
            str(payload.get("path", "")),
            str(payload.get("base_id") or "") or None,
        )
    except FileNotFoundError as exc:
        raise _fail(404, exc) from exc
    except ValueError as exc:
        raise _fail(404, exc) from exc


@router.put("/api/rag/config")
def api_set_rag_config(payload: dict):
    try:
        return get_service().set_rag_folder(str(payload.get("path", "")))
    except ValueError as exc:
        raise _fail(400, exc) from exc


@router.post("/api/rag/reindex")
def api_reindex_rag(base_id: str | None = None, force: bool = False):
    try:
        return get_service().start_rag_scan(base_id, force=force)
    except FileNotFoundError as exc:
        raise _fail(400, exc) from exc
    except RuntimeError as exc:
        raise _fail(409, exc) from exc
    except ValueError as exc:
        raise _fail(400, exc) from exc


@router.get("/api/rag/scan")
def api_get_rag_scan():
    return get_service().get_rag_scan_job()


@router.post("/api/rag/scan/pause")
def api_pause_rag_scan():
    return get_service().pause_rag_scan()


@router.post("/api/rag/scan/stop")
def api_stop_rag_scan():
    return get_service().stop_rag_scan()


@router.post("/api/rag/scan/resume")
def api_resume_rag_scan():
    try:
        return get_service().resume_rag_scan()
    except FileNotFoundError as exc:
        raise _fail(400, exc) from exc
    except RuntimeError as exc:
        raise _fail(409, exc) from exc
    except ValueError as exc:
        raise _fail(400, exc) from exc


@router.post("/api/rag/scan/decision")
def api_decide_rag_scan_error(payload: dict):
    try:
        return get_service().decide_rag_scan_error(str(payload.get("decision", "")))
    except ValueError as exc:
        raise _fail(409, exc) from exc


@router.post("/api/rag/scan/schedule")
def api_schedule_rag_scan(payload: dict):
    try:
        return get_service().schedule_rag_scan_resume(str(payload.get("resume_at", "")))
    except ValueError as exc:
        raise _fail(400, exc) from exc


@router.delete("/api/rag/index")
def api_clear_rag_index(base_id: str | None = None):
    try:
        return get_service().clear_rag_index(base_id)
    except ValueError as exc:
        raise _fail(404, exc) from exc
