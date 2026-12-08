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

