import json
import os
import re
import signal
import sys

import starlette

from modules.timer import startup_timer


def gradio_server_name():
    from modules.shared_cmd_options import cmd_opts

    if cmd_opts.server_name:
        return cmd_opts.server_name
    else:
        return "0.0.0.0" if cmd_opts.listen else None


def fix_torch_version():
    import torch

    # truncate version number of nightly/local build of PyTorch
    if ".dev" in torch.__version__ or "+git" in torch.__version__:
        torch.__long_version__ = torch.__version__
        torch.__version__ = re.search(r"[\d.]+[\d]", torch.__version__).group(0)


def fix_asyncio_event_loop_policy():
    """
    The default `asyncio` event loop policy only automatically creates
    event loops in the main threads. Other threads must create event
    loops explicitly or `asyncio.get_event_loop` and `.IOLoop.current`
    will fail. Installing this policy allows event loops to be created
    automatically on any thread, matching the behavior of Tornado prior to 5.0
    """

    import asyncio

    if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        # "Any thread" and "selector" should be orthogonal, but there's not a clean
        # interface for composing policies so pick the right base.
        _BasePolicy = asyncio.WindowsSelectorEventLoopPolicy  # type: ignore
    else:
        _BasePolicy = asyncio.DefaultEventLoopPolicy

    class AnyThreadEventLoopPolicy(_BasePolicy):  # type: ignore
        """Event loop policy that allows loop creation on any thread.
        Usage::

            asyncio.set_event_loop_policy(AnyThreadEventLoopPolicy())
        """

        def get_event_loop(self) -> asyncio.AbstractEventLoop:
            try:
                return super().get_event_loop()
            except (RuntimeError, AssertionError):
                # This was an AssertionError in python 3.4.2 (which ships with debian jessie)
                # and changed to a RuntimeError in 3.4.3.
                # "There is no current event loop in thread %r"
                loop = self.new_event_loop()
                self.set_event_loop(loop)
                return loop

    asyncio.set_event_loop_policy(AnyThreadEventLoopPolicy())


def restore_config_state_file():
    from modules import config_states, shared

    config_state_file = shared.opts.restore_config_state_file
    if config_state_file == "":
        return

    shared.opts.restore_config_state_file = ""
    shared.opts.save(shared.config_filename)

    if os.path.isfile(config_state_file):
        print(f"*** About to restore extension state from file: {config_state_file}")
        with open(config_state_file, "r", encoding="utf-8") as f:
            config_state = json.load(f)
            config_states.restore_extension_config(config_state)
        startup_timer.record("restore extension config")
    elif config_state_file:
        print(f"!!! Config state backup not found: {config_state_file}")


def validate_tls_options():
    from modules.shared_cmd_options import cmd_opts

    if not (cmd_opts.tls_keyfile and cmd_opts.tls_certfile):
        return

    try:
        if not os.path.exists(cmd_opts.tls_keyfile):
            print("Invalid path to TLS keyfile given")
        if not os.path.exists(cmd_opts.tls_certfile):
            print(f"Invalid path to TLS certfile: '{cmd_opts.tls_certfile}'")
    except TypeError:
        cmd_opts.tls_keyfile = cmd_opts.tls_certfile = None
        print("TLS setup invalid, running webui without TLS")
    else:
        print("Running with TLS")
    startup_timer.record("TLS")


def get_gradio_auth_creds():
    """
    Convert the gradio_auth and gradio_auth_path commandline arguments into
    an iterable of (username, password) tuples.
    """
    from modules.shared_cmd_options import cmd_opts

    def process_credential_line(s):
        s = s.strip()
        if not s:
            return None
        return tuple(s.split(":", 1))

    if cmd_opts.gradio_auth:
        for cred in cmd_opts.gradio_auth.split(","):
            cred = process_credential_line(cred)
            if cred:
                yield cred

    if cmd_opts.gradio_auth_path:
        with open(cmd_opts.gradio_auth_path, "r", encoding="utf8") as file:
            for line in file.readlines():
                for cred in line.strip().split(","):
                    cred = process_credential_line(cred)
                    if cred:
                        yield cred


def dumpstacks():
    import threading
    import traceback

    id2name = {th.ident: th.name for th in threading.enumerate()}
    code = []
    for threadId, stack in sys._current_frames().items():
        code.append(f"\n# Thread: {id2name.get(threadId, '')}({threadId})")
        for filename, lineno, name, line in traceback.extract_stack(stack):
            code.append(f"""File: "{filename}", line {lineno}, in {name}""")
            if line:
                code.append("  " + line.strip())

    print("\n".join(code))


def configure_sigint_handler():
    # make the program just exit at Ctrl + C without waiting for anything

    from modules import shared

    def sigint_handler(sig, frame):
        print(f"Interrupted with signal {sig} in {frame}")

        if shared.opts.dump_stacks_on_signal:
            dumpstacks()

        os._exit(0)

    if not os.environ.get("COVERAGE_RUN"):
        # Don't install the immediate-quit handler when running under coverage,
        # as then the coverage report won't be generated.
        signal.signal(signal.SIGINT, sigint_handler)


def reserve_memory():
    from backend.memory_management import set_reserved_memory
    from modules.shared import opts

    set_reserved_memory(opts.setting_allocated_vram)


def clear_references():
    from backend.args import dynamic_args

    dynamic_args.ref_latents.clear()


def configure_opts_onchange():
    from modules import shared, ui_tempdir

    shared.opts.onchange("temp_dir", ui_tempdir.on_tmpdir_changed)
    shared.opts.onchange("gradio_theme", shared.reload_gradio_theme)
    shared.opts.onchange("setting_allocated_vram", reserve_memory)
    shared.opts.onchange("klein_do_reference", clear_references)
    shared.opts.onchange("anima_do_reference", clear_references)
    shared.opts.onchange("krea2_do_reference", clear_references)
    shared.opts.onchange("moss_do_reference", clear_references)
    startup_timer.record("opts onchange")


class _GradioFastPropChangeMiddleware:
    """Pure ASGI middleware that patches Gradio 4.40.0's Blocks-*.js bundle in memory
    so user-originated `prop_change` ("value") events update `instance_map` in O(1)
    without re-rendering the entire component tree on every keystroke or slider tick.
    Falls back transparently to the unmodified Gradio asset if patterns don't match.
    """

    _PATCHES = (
        # 1. Blocks.svelte: tag user-originated "value" prop_change events as `_silent`
        (
            'const{id:B,prop:ne,value:X}=W.detail;D([{id:B,prop:ne,value:X}])',
            'const{id:B,prop:ne,value:X}=W.detail;D([{id:B,prop:ne,value:X,_silent:ne==="value"}])',
        ),
        # 2. init.ts (`update_value`): O(1) fast-path write to `instance_map[id].props.value`
        #    when no server layout flush (`v`) is pending, skipping `layout_store.update()`
        (
            'function b(h){h&&(Vt.push(h),v||(v=!0,p.set(!0),requestAnimationFrame(w)))}',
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


def setup_middleware(app):
    from starlette.middleware.gzip import GZipMiddleware

    app.user_middleware.append(starlette.middleware.Middleware(_GradioFastPropChangeMiddleware))
    app.user_middleware.insert(0, starlette.middleware.Middleware(GZipMiddleware, minimum_size=1000))
    configure_cors_middleware(app)
    app.build_middleware_stack()  # rebuild middleware stack on-the-fly


def configure_cors_middleware(app):
    from starlette.middleware.cors import CORSMiddleware

    from modules.shared_cmd_options import cmd_opts

    cors_options = {
        "allow_methods": ["*"],
        "allow_headers": ["*"],
        "allow_credentials": True,
    }
    if cmd_opts.cors_allow_origins:
        cors_options["allow_origins"] = cmd_opts.cors_allow_origins.split(",")
    if cmd_opts.cors_allow_origins_regex:
        cors_options["allow_origin_regex"] = cmd_opts.cors_allow_origins_regex

    app.user_middleware.insert(0, starlette.middleware.Middleware(CORSMiddleware, **cors_options))
