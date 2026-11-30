# Gradio 4 server-side monkey-patch fixes ; can probably be removed once upgraded to Gradio 6...?

import os.path


class GradioFastPropChangeMiddleware:
    """
    Pure ASGI middleware that patches Gradio 4.40.0's Blocks-*.js bundle in memory
    so user-originated `prop_change` ("value") events update `instance_map` in O(1)
    without re-rendering the entire component tree on every keystroke or slider tick.
    Falls back transparently to the unmodified Gradio asset if patterns don't match.
    """

    _PATCHES = (
        # 1. Blocks.svelte: tag user-originated "value" prop_change events as `_silent`
        (
            "const{id:B,prop:ne,value:X}=W.detail;D([{id:B,prop:ne,value:X}])",
            'const{id:B,prop:ne,value:X}=W.detail;D([{id:B,prop:ne,value:X,_silent:ne==="value"}])',
        ),
        # 2. init.ts (`update_value`): O(1) fast-path write to `instance_map[id].props.value`
        #    when no server layout flush (`v`) is pending, skipping `layout_store.update()`
        (
            "function b(h){h&&(Vt.push(h),v||(v=!0,p.set(!0),requestAnimationFrame(w)))}",
            'function b(h){if(!v&&h&&h.length===1&&h[0]&&h[0]._silent&&s[h[0].id]){const y=h[0],$=s[y.id];let E;y.value instanceof Map?E=new Map(y.value):y.value instanceof Set?E=new Set(y.value):Array.isArray(y.value)?E=[...y.value]:y.value===null?E=null:typeof y.value=="object"?E={...y.value}:E=y.value;$.props[y.prop]=E;return}h&&(Vt.push(h),v||(v=!0,p.set(!0),requestAnimationFrame(w)))}',
        ),
        # 3. Render.svelte: avoid allocating `o.children.filter(...)` on non-statustracker nodes
        #    and memoize `new Gradio(...)` (`nr`) across root updates when `o.id` is unchanged
        (
            'l.$$.update=()=>{l.$$.dirty&1&&t(0,o.children=o.children&&o.children.filter(w=>{const b=o.type!=="statustracker";return b||g.push(w),b}),o),l.$$.dirty&1&&o.type==="form"&&(o.children?.every(w=>!w.props.visible)?t(0,o.props.visible=!1,o):t(0,o.props.visible=!0,o)),l.$$.dirty&831&&t(6,n=new nr(o.id,a,_,r,i,c,u,cu,f))}',
            'l.$$.update=()=>{l.$$.dirty&1&&o.type==="statustracker"&&o.children&&o.children.length&&(g.push(...o.children),t(0,o.children=[],o)),l.$$.dirty&1&&o.type==="form"&&(o.children?.every(w=>!w.props.visible)?t(0,o.props.visible=!1,o):t(0,o.props.visible=!0,o)),(!n||n._fid!==o.id||(l.$$.dirty&830))&&(t(6,n=new nr(o.id,a,_,r,i,c,u,cu,f)),n._fid=o.id)}',
        ),
    )

    def __init__(self, app):
        self.app = app
        self._cache = {}

    def _get_patched(self, basename: str):
        if basename in self._cache:
            return self._cache[basename]

        import hashlib

        import gradio

        assets_dir = os.path.join(os.path.dirname(gradio.__file__), "templates", "frontend", "assets")
        file_path = os.path.join(assets_dir, basename)
        if not os.path.isfile(file_path):
            self._cache[basename] = None
            return None

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        if not all(old in content for old, _ in self._PATCHES):
            print(f"[Forge] Gradio fast prop_change patch skipped for {basename} (Gradio version mismatch)")
            self._cache[basename] = None
            return None

        for old, new in self._PATCHES:
            content = content.replace(old, new, 1)

        payload = content.encode("utf-8")
        etag = f'"{hashlib.sha256(payload).hexdigest()[:32]}"'
        self._cache[basename] = (payload, etag)
        print(f"[Forge] Applied Gradio O(1) prop_change patch to {basename}")
        return self._cache[basename]

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope.get("method") == "GET":
            path = scope.get("path", "")
            if "/assets/Blocks-" in path and path.endswith(".js"):
                basename = os.path.basename(path)
                if basename.startswith("Blocks-") and basename.endswith(".js"):
                    patched = self._get_patched(basename)
                    if patched is not None:
                        from starlette.responses import Response

                        payload, etag = patched
                        req_headers = {k.lower(): v for k, v in scope.get("headers", ())}
                        if req_headers.get(b"if-none-match", b"").decode("latin-1") == etag:
                            resp = Response(
                                status_code=304,
                                headers={"ETag": etag, "X-Forge-Gradio-Patch": "fast-prop-change"},
                            )
                        else:
                            resp = Response(
                                content=payload,
                                media_type="application/javascript",
                                headers={
                                    "ETag": etag,
                                    "Cache-Control": "no-cache",
                                    "X-Forge-Gradio-Patch": "fast-prop-change",
                                },
                            )
                        await resp(scope, receive, send)
                        return

        await self.app(scope, receive, send)


class GradioTooManyArgsWarnMiddleware:
    """
    Pure ASGI middleware that patches Gradio 4.40.0's index-*.js bundle in memory to
    silence the false-positive "Too many arguments provided for the endpoint." console
    warning. Gradio's api_info omits skip_api inputs (e.g. gr.State) while the queue
    payload still carries their values positionally, so the client-side validator
    always sees more args than declared parameters. The extra args are required
    server-side, so only the warning is removed, never the args.
    Falls back transparently to the unmodified Gradio asset if the pattern doesn't match.
    """

    _JS_PATCHES = (
        (
            'console.warn("Too many arguments provided for the endpoint.")',
            "0",
        ),
    )

    def __init__(self, app):
        self.app = app
        self._cache = {}

    def _get_patched(self, basename: str):
        if basename in self._cache:
            return self._cache[basename]

        import hashlib

        import gradio

        assets_dir = os.path.join(os.path.dirname(gradio.__file__), "templates", "frontend", "assets")
        file_path = os.path.join(assets_dir, basename)
        if not os.path.isfile(file_path):
            self._cache[basename] = None
            return None

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        if not all(old in content for old, _ in self._JS_PATCHES):
            print(f"[Forge] Gradio too-many-args warn patch skipped for {basename} (Gradio version mismatch)")
            self._cache[basename] = None
            return None

        for old, new in self._JS_PATCHES:
            content = content.replace(old, new, 1)

        payload = content.encode("utf-8")
        etag = f'"{hashlib.sha256(payload).hexdigest()[:32]}"'
        self._cache[basename] = (payload, etag)
        print(f"[Forge] Applied Gradio too-many-args warn patch to {basename}")
        return self._cache[basename]

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "GET":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if "/assets/index-" in path and path.endswith(".js"):
            basename = os.path.basename(path)
            if basename.startswith("index-") and basename.endswith(".js"):
                patched = self._get_patched(basename)
                if patched is not None:
                    from starlette.responses import Response

                    payload, etag = patched
                    req_headers = {k.lower(): v for k, v in scope.get("headers", ())}
                    if req_headers.get(b"if-none-match", b"").decode("latin-1") == etag:
                        resp = Response(
                            status_code=304,
                            headers={"ETag": etag, "X-Forge-Gradio-Patch": "too-many-args-warn"},
                        )
                    else:
                        resp = Response(
                            content=payload,
                            media_type="application/javascript",
                            headers={
                                "ETag": etag,
                                "Cache-Control": "no-cache",
                                "X-Forge-Gradio-Patch": "too-many-args-warn",
                            },
                        )
                    await resp(scope, receive, send)
                    return

        await self.app(scope, receive, send)


class GradioHiddenTabWarnMiddleware:
    """
    Pure ASGI middleware that patches Gradio 4.40.0's Tabs-*.js bundle in memory to
    silence the "Attempted to select a non-interactive or hidden tab." console warning.
    The WebUI selects tabs that scripts hide (or that are not yet interactive), which
    Gradio handles gracefully by not selecting the tab and logging the warning. Only
    the warning is removed, never the behavior.
    Falls back transparently to the unmodified Gradio asset if the pattern doesn't match.
    """

    _JS_PATCHES = (
        (
            'console.warn("Attempted to select a non-interactive or hidden tab.")',
            "0",
        ),
    )

    def __init__(self, app):
        self.app = app
        self._cache = {}

    def _get_patched(self, basename: str):
        if basename in self._cache:
            return self._cache[basename]

        import hashlib

        import gradio

        assets_dir = os.path.join(os.path.dirname(gradio.__file__), "templates", "frontend", "assets")
        file_path = os.path.join(assets_dir, basename)
        if not os.path.isfile(file_path):
            self._cache[basename] = None
            return None

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        if not all(old in content for old, _ in self._JS_PATCHES):
            print(f"[Forge] Gradio hidden tab warn patch skipped for {basename} (Gradio version mismatch)")
            self._cache[basename] = None
            return None

        for old, new in self._JS_PATCHES:
            content = content.replace(old, new, 1)

        payload = content.encode("utf-8")
        etag = f'"{hashlib.sha256(payload).hexdigest()[:32]}"'
        self._cache[basename] = (payload, etag)
        print(f"[Forge] Applied Gradio hidden tab warn patch to {basename}")
        return self._cache[basename]

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "GET":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if "/assets/Tabs-" in path and path.endswith(".js"):
            basename = os.path.basename(path)
            if basename.startswith("Tabs-") and basename.endswith(".js"):
                patched = self._get_patched(basename)
                if patched is not None:
                    from starlette.responses import Response

                    payload, etag = patched
                    req_headers = {k.lower(): v for k, v in scope.get("headers", ())}
                    if req_headers.get(b"if-none-match", b"").decode("latin-1") == etag:
                        resp = Response(
                            status_code=304,
                            headers={"ETag": etag, "X-Forge-Gradio-Patch": "hidden-tab-warn"},
                        )
                    else:
                        resp = Response(
                            content=payload,
                            media_type="application/javascript",
                            headers={
                                "ETag": etag,
                                "Cache-Control": "no-cache",
                                "X-Forge-Gradio-Patch": "hidden-tab-warn",
                            },
                        )
                    await resp(scope, receive, send)
                    return

        await self.app(scope, receive, send)


class GradioConsoleWarnFilterMiddleware:
    """
    Pure ASGI middleware that injects a console.warn filter into the Gradio HTML page
    before </head>, silencing the warnings suppressed by the JS patches above. The
    /assets route sends no Cache-Control, so browsers cache the bundles heuristically
    and may keep running stale unpatched copies; the page itself is always re-fetched,
    so this covers cached browsers too.
    """

    _HTML_MARKER = b'id="forge-gradio-warn-filter"'
    _HTML_SCRIPT = b'<script id="forge-gradio-warn-filter">' b'(function(){var m=["Too many arguments provided for the endpoint.","Attempted to select a non-interactive or hidden tab."];' b"var o=console.warn;" b"console.warn=function(){" b'if(arguments.length&&typeof arguments[0]=="string"){for(var i=0;i<m.length;i++){if(arguments[0].indexOf(m[i])!==-1)return;}}' b"o.apply(console,arguments);};})();</script>"

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "GET":
            await self.app(scope, receive, send)
            return

        # The HTML page (also under --subpath, e.g. /foo/) is always re-fetched, so
        # inject the console.warn filter there to cover stale cached JS bundles.
        path = scope.get("path", "")
        segments = [s for s in path.split("/") if s]
        if not (path == "/" or (path.endswith("/") and len(segments) == 1)):
            await self.app(scope, receive, send)
            return

        start = None
        body = b""

        async def buffer(message):
            nonlocal start, body
            if message["type"] == "http.response.start":
                start = message
            else:
                body += message.get("body", b"")

        await self.app(scope, receive, buffer)
        if start is None:
            return
        headers = {k.lower(): v for k, v in start.get("headers", ())}
        if b"text/html" in headers.get(b"content-type", b"") and b"</head>" in body and self._HTML_MARKER not in body:
            body = body.replace(b"</head>", self._HTML_SCRIPT + b"</head>", 1)
            start = {
                **start,
                "headers": [
                    *[(k, v) for k, v in start["headers"] if k.lower() != b"content-length"],
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        await send(start)
        await send({"type": "http.response.body", "body": body})
