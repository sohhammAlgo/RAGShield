"""ASGI middleware: request body limits that also hold for chunked uploads, and conservative security headers."""
import json

_TOO_LARGE = {"error": {"code": "payload_too_large", "message": "Request body is too large."}}


class _TooLarge(Exception):
    pass


class BodySizeLimitMiddleware:
    """Rejects oversized bodies before they are parsed. Checks Content-Length up front and also counts bytes while the
    body streams, so a client cannot bypass the limit with chunked transfer or a lying header."""

    def __init__(self, app, upload_limit: int, json_limit: int):
        self.app, self.upload_limit, self.json_limit = app, upload_limit, json_limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD", "OPTIONS", "DELETE"):
            return await self.app(scope, receive, send)
        headers = {k.lower(): v for k, v in scope["headers"]}
        multipart = headers.get(b"content-type", b"").lower().startswith(b"multipart/form-data")
        limit = self.upload_limit + 64 * 1024 if multipart else self.json_limit  # multipart framing overhead
        length = headers.get(b"content-length", b"")
        if length.isdigit() and int(length) > limit:
            return await self._reject(send)
        received, started, exceeded = 0, False, False

        async def limited_receive():
            nonlocal received, exceeded
            msg = await receive()
            if msg["type"] == "http.request":
                received += len(msg.get("body", b""))
                if received > limit:
                    exceeded = True
                    raise _TooLarge
            return msg

        async def tracking_send(msg):
            # FastAPI wraps body-read errors into a generic 400; if the limit was what failed, answer 413 instead.
            nonlocal started
            if exceeded:
                if not started:
                    started = True
                    await self._reject(send)
                return  # swallow whatever the application tried to send
            started = started or msg["type"] == "http.response.start"
            await send(msg)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _TooLarge:
            if not started:
                await self._reject(send)

    @staticmethod
    async def _reject(send):
        body = json.dumps(_TOO_LARGE).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()), (b"connection", b"close")]})
        await send({"type": "http.response.body", "body": body})


class SecurityHeadersMiddleware:
    """nosniff / no-framing / no-referrer / no-store on every response; a strict CSP on API responses (not on the interactive docs)."""

    DOCS = ("/docs", "/redoc")

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        docs = scope["path"].startswith(self.DOCS)

        async def send_with_headers(msg):
            if msg["type"] == "http.response.start":
                have = {k.lower() for k, _ in msg["headers"]}
                extra = [(b"x-content-type-options", b"nosniff"), (b"x-frame-options", b"DENY"), (b"referrer-policy", b"no-referrer")]
                if b"cache-control" not in have:
                    extra.append((b"cache-control", b"no-store"))
                if not docs:
                    extra.append((b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'"))
                msg = {**msg, "headers": [*msg["headers"], *[h for h in extra if h[0] not in have]]}
            await send(msg)

        await self.app(scope, receive, send_with_headers)
