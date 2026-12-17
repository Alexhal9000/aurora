"""Local Aurora endpoints for the Marketplace (Storefront dialog; beta testers only).

All of them only act for a beta-tester engine session (engineAuth.is_beta_session), like the
beta-only AI model downloads. The lab token travels in the POST body (never in a URL),
as for /ai-models/foundation/download/. ``directory`` is checked by the global
networkFolders.NetworkPathPermission, so network sessions stay inside shared folders.
The work itself is in marketClient.py.
"""

from __future__ import annotations

from django.http import FileResponse, HttpResponse
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from . import marketClient
from .engineAuth import is_beta_session
from .landmarkSchemes import LandmarkSchemeError, resolve_request_scheme

BETA_ONLY_MESSAGE = "The Aurora Marketplace is open to Aurora beta testers only."


class _MarketView(APIView):
    def initial(self, request, *args, **kwargs):
        super().initial(request, *args, **kwargs)
        if not is_beta_session(getattr(request, "aurora_session", None)):
            from rest_framework.exceptions import PermissionDenied
            raise PermissionDenied(BETA_ONLY_MESSAGE)


def _body(request) -> dict:
    data = request.data
    return data if isinstance(data, dict) else {}


def _error(exc, code=status.HTTP_400_BAD_REQUEST):
    return Response({"error": str(exc)}, status=code)


class MarketLabView(_MarketView):
    """POST {token, lab_origin, path, params}: browse proxy to <lab>/auroraMarket/<path>."""

    def post(self, request):
        body = _body(request)
        try:
            data = marketClient.lab_get(str(body.get("token") or ""), str(body.get("lab_origin") or ""),
                                        str(body.get("path") or ""), body.get("params") or {})
        except marketClient.MarketError as exc:
            return _error(exc, status.HTTP_502_BAD_GATEWAY)
        return Response(data)


class MarketPreviewView(_MarketView):
    """POST {token, lab_origin, item}: an item's preview.png (cached on this computer)."""

    def post(self, request):
        body = _body(request)
        try:
            data = marketClient.preview_bytes(str(body.get("token") or ""), str(body.get("lab_origin") or ""),
                                              str(body.get("item") or ""))
        except marketClient.MarketError as exc:
            return _error(exc, status.HTTP_404_NOT_FOUND)
        response = HttpResponse(data, content_type="image/png")
        response["Cache-Control"] = "private, max-age=86400"
        response["X-Content-Type-Options"] = "nosniff"
        return response


class MarketCandidatesView(_MarketView):
    """GET ?directory=[&subject=]: atlas edits and landmark files the open project can share.

    ``subject`` (optional) picks a scan that is an atlas built outside Aurora instead of
    the promoted ReferenceAtlas (marketClient external atlases).
    """

    def get(self, request):
        directory = request.query_params.get("directory") or ""
        if not directory:
            return _error("Open a project first.")
        # Landmark schemes: ?landmark_scheme=<id> (else the project's active scheme).
        try:
            scheme_id = resolve_request_scheme(request, directory)
        except LandmarkSchemeError as exc:
            return _error(exc)
        try:
            return Response(marketClient.project_candidates(
                directory, scheme_id, request.query_params.get("subject") or None))
        except marketClient.MarketError as exc:
            return _error(exc)


class MarketUploadView(_MarketView):
    """POST the upload dialog's choices + report pages; uploads in the background."""

    def post(self, request):
        body = _body(request)
        # Landmark schemes: which scheme's landmark files are uploaded (body landmark_scheme,
        # else the project's active scheme); validated before anything is staged.
        try:
            scheme_id = resolve_request_scheme(request, str(body.get("directory") or ""))
        except LandmarkSchemeError as exc:
            return _error(exc)
        try:
            marketClient.start_upload(body, scheme_id)
        except marketClient.MarketError as exc:
            return _error(exc)
        return Response(marketClient.status_payload(), status=status.HTTP_202_ACCEPTED)


class MarketDownloadView(_MarketView):
    """POST {token, lab_origin, item}: verified download into the local library."""

    def post(self, request):
        body = _body(request)
        try:
            marketClient.start_download(str(body.get("token") or ""), str(body.get("lab_origin") or ""),
                                        str(body.get("item") or ""))
        except marketClient.MarketError as exc:
            return _error(exc)
        return Response(marketClient.status_payload(), status=status.HTTP_202_ACCEPTED)


class MarketStatusView(_MarketView):
    def get(self, request):
        return Response(marketClient.status_payload())


class MarketCancelView(_MarketView):
    def post(self, request):
        marketClient.cancel()
        return Response(marketClient.status_payload())


class MarketLibraryView(_MarketView):
    """GET: items downloaded to this computer."""

    def get(self, request):
        return Response({"items": marketClient.library()})


class MarketLibraryFileView(_MarketView):
    """GET ?item=&name=: report.pdf, preview.png or the JSON files of a downloaded item."""

    def get(self, request):
        try:
            path, content_type = marketClient.library_file(request.query_params.get("item") or "",
                                                           request.query_params.get("name") or "")
        except marketClient.MarketError as exc:
            return _error(exc, status.HTTP_404_NOT_FOUND)
        response = FileResponse(path.open("rb"), content_type=content_type)
        response["X-Content-Type-Options"] = "nosniff"
        response["Content-Disposition"] = f'inline; filename="{path.name}"'
        return response



class MarketLibraryZipView(_MarketView):
    """GET ?items=<uuid>,<uuid>&name=<file name>: one zip of downloaded items (Download all)."""

    def get(self, request):
        items = [u.strip() for u in (request.query_params.get("items") or "").split(",")]
        try:
            handle, size = marketClient.library_zip(items)
        except marketClient.MarketError as exc:
            return _error(exc)
        name = marketClient._zip_folder_name(request.query_params.get("name") or "", "")
        name = name.rstrip("_") or "aurora_marketplace"
        response = FileResponse(handle, content_type="application/zip")
        response["Content-Length"] = str(size)
        response["X-Content-Type-Options"] = "nosniff"
        response["Content-Disposition"] = f'attachment; filename="{name}.zip"'
        return response


# ---------------------------------------------------------------------------
# "Download and add to current project" (pipeline/marketProjectImport.py)
# ---------------------------------------------------------------------------

class MarketProjectImportPlanView(_MarketView):
    """POST {token, lab_origin, directory, collection}: what the import would add (atlas
    grid per extraction scaling, scan name, landmark schemes, current reference)."""

    def post(self, request):
        from . import marketProjectImport
        body = _body(request)
        try:
            return Response(marketProjectImport.import_plan(
                str(body.get("token") or ""), str(body.get("lab_origin") or ""),
                str(body.get("directory") or ""), str(body.get("collection") or "")))
        except marketClient.MarketError as exc:
            return _error(exc)


class MarketProjectImportPlaceView(_MarketView):
    """POST {token, lab_origin, directory, collection}: background job that downloads what is
    missing (verified) and places the atlas in the project root (status: /aurora-market/status/)."""

    def post(self, request):
        from . import marketProjectImport
        body = _body(request)
        try:
            marketProjectImport.start_place(
                str(body.get("token") or ""), str(body.get("lab_origin") or ""),
                str(body.get("directory") or ""), str(body.get("collection") or ""))
        except marketClient.MarketError as exc:
            return _error(exc)
        return Response(marketClient.status_payload(), status=status.HTTP_202_ACCEPTED)


class MarketProjectImportFinishView(_MarketView):
    """POST {directory, scan_name, reference_mode}: after extraction, set the published
    threshold, write the landmark sets into their schemes and record the Marketplace link."""

    def post(self, request):
        from . import marketProjectImport
        body = _body(request)
        try:
            return Response(marketProjectImport.finish_import(
                str(body.get("directory") or ""), str(body.get("scan_name") or ""),
                str(body.get("reference_mode") or "keep")))
        except marketClient.MarketError as exc:
            return _error(exc)
        except LandmarkSchemeError as exc:
            return _error(exc)
        except Exception:  # noqa: BLE001 - the scan's transaction already rolled it back
            import logging
            logging.getLogger(__name__).exception("Marketplace import: finish failed")
            return _error("The import could not be finished (details in the Aurora log). Try again.",
                          status.HTTP_500_INTERNAL_SERVER_ERROR)


class MarketProjectImportDiscardView(_MarketView):
    """POST {directory, scan_name}: undo an import that was placed but not extracted."""

    def post(self, request):
        from . import marketProjectImport
        body = _body(request)
        try:
            return Response(marketProjectImport.discard_import(
                str(body.get("directory") or ""), str(body.get("scan_name") or "")))
        except marketClient.MarketError as exc:
            return _error(exc)


# ---------------------------------------------------------------------------
# "Inherit landmarks to current reference" (marketInherit.py). The heavy steps run through
# the app's own endpoints on the sandbox; these views say what to run and judge the result.
# ---------------------------------------------------------------------------

def _inherit_call(fn, *args, **kwargs):
    """Run one marketInherit step: MarketError -> 400 with its message; anything else is
    logged and answered with a short message (details in the Aurora log)."""
    try:
        return Response(fn(*args, **kwargs))
    except (marketClient.MarketError, LandmarkSchemeError) as exc:
        return _error(exc)
    except Exception:  # noqa: BLE001 - logged; the real project is only written at accept
        import logging
        logging.getLogger(__name__).exception("Marketplace inherit: %s failed", getattr(fn, "__name__", fn))
        return _error("This step could not be completed (details in the Aurora log).",
                      status.HTTP_500_INTERNAL_SERVER_ERROR)


class MarketInheritStartView(_MarketView):
    """POST {action: 'begin', token, lab_origin, directory, collection}: background job
    (status: /aurora-market/status/) that downloads what is missing and builds the sandbox;
    POST {action: 'finish', directory}: after the dialog extracted the atlas in the sandbox."""

    def post(self, request):
        from . import marketInherit
        body = _body(request)
        directory = str(body.get("directory") or "")
        if body.get("action") == "finish":
            return _inherit_call(marketInherit.finish_prepare, directory)
        try:
            marketInherit.begin(str(body.get("token") or ""), str(body.get("lab_origin") or ""),
                                directory, str(body.get("collection") or ""))
        except marketClient.MarketError as exc:
            return _error(exc)
        return Response(marketClient.status_payload(), status=status.HTTP_202_ACCEPTED)


class _MarketInheritStepView(_MarketView):
    """POST {directory, action: 'plan' | 'judge' | 'continue', method?, mode?}."""
    step = ""

    def post(self, request):
        from . import marketInherit
        body = _body(request)
        directory = str(body.get("directory") or "")
        action = body.get("action")
        if action == "plan":
            return _inherit_call(marketInherit.plan_step, directory, self.step, body.get("method") or None)
        if action == "judge":
            mode = "manual" if body.get("mode") == "manual" else "auto"
            return _inherit_call(marketInherit.judge_step, directory, self.step, mode)
        if action == "continue":
            return _inherit_call(marketInherit.continue_with, directory, self.step)
        return _error("Unknown action.")


class MarketInheritRigidView(_MarketInheritStepView):
    step = "rigid"


class MarketInheritElasticView(_MarketInheritStepView):
    step = "elastic"


class MarketInheritPropagateView(_MarketView):
    """POST {directory, snap: null (automatic) | true | false,
    set_options: {<landmark item uuid>: {snap: null | true | false, shell: true | false}}}."""

    def post(self, request):
        from . import marketInherit
        body = _body(request)
        snap = body.get("snap")
        options = {}
        raw = body.get("set_options")
        if isinstance(raw, dict):
            for item, opt in raw.items():
                if not isinstance(opt, dict):
                    continue
                choice = opt.get("snap")
                options[str(item)] = {"snap": None if choice is None else bool(choice),
                                      "shell": bool(opt.get("shell", True))}
        return _inherit_call(marketInherit.propagate, str(body.get("directory") or ""),
                             None if snap is None else bool(snap), options)


class MarketInheritAcceptView(_MarketView):
    """POST {directory}: write the inherited sets onto the reference; deletes the sandbox."""

    def post(self, request):
        from . import marketInherit
        return _inherit_call(marketInherit.accept, str(_body(request).get("directory") or ""))


class MarketInheritDiscardView(_MarketView):
    """POST {directory}: delete the sandbox (nothing in the project changes)."""

    def post(self, request):
        from . import marketInherit
        return _inherit_call(marketInherit.discard, str(_body(request).get("directory") or ""))


class MarketInheritStateView(_MarketView):
    """POST {directory}: steps, verdicts and landmark positions for the dialog."""

    def post(self, request):
        from . import marketInherit
        return _inherit_call(marketInherit.public_state, str(_body(request).get("directory") or ""))
