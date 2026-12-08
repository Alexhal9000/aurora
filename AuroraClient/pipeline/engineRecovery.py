"""What the page shows after Aurora stopped unexpectedly (Aurora 2.0.3+).

When an engine dies in the middle of a task (out of memory, a native crash), the next
engine finds the dead one's flight record and turns it into a crash record
(pipeline/resourceGovernor.py, layer 4): what was running, how much memory was free, and
what happens next. This endpoint hands that record to the page, which shows it once in
plain words, and lets the person dismiss it.

* GET  /engine-recovery/ -> {"crash": null} or {"crash": {at, verdict, headline, detail,
  next}} while the record has not been dismissed. verdict: "out_of_memory" | "unknown".
* POST /engine-recovery/ {"acknowledge": true} -> {"ok": true}; the notice is not shown
  again (the record stays on disk for reports: resourceGovernor.status()).

Only the sentences are sent, never folders or scan names (a network member may read
this on a shared computer). Lease free and never a job (engineAuth
LEASE_FREE_PATH_PREFIXES, engineJobs._IGNORED_PREFIXES): asking must not take the
computer from whoever uses it.
"""

from __future__ import annotations

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from pipeline import resourceGovernor

_PUBLIC_KEYS = ("at", "verdict", "headline", "detail", "next")


class EngineRecoveryView(APIView):
    authentication_classes = []
    permission_classes = []

    def get(self, request, *args, **kwargs):
        if getattr(request, "aurora_session", None) is None:
            return Response({"code": "engine_session_required"}, status=status.HTTP_401_UNAUTHORIZED)
        crash = resourceGovernor.last_crash()
        if not crash:
            return Response({"crash": None})
        return Response({"crash": {key: crash.get(key) for key in _PUBLIC_KEYS}})

    def post(self, request, *args, **kwargs):
        if getattr(request, "aurora_session", None) is None:
            return Response({"code": "engine_session_required"}, status=status.HTTP_401_UNAUTHORIZED)
        if request.data.get("acknowledge"):
            resourceGovernor.acknowledge_crash()
        return Response({"ok": True})
