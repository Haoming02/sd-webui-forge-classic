// https://github.com/Haoming02/sd-webui-forge-classic/issues/1051#issuecomment-4414473943

(function () {
    function keepAlive() {
        const _raf = window.requestAnimationFrame.bind(window);
        const _caf = window.cancelAnimationFrame.bind(window);
        const bgPending = new Map();
        let bgId = 1 << 24;

        window.requestAnimationFrame = function (cb) {
            if (!document.hidden) return _raf(cb);
            const id = bgId++;
            const timer = setTimeout(() => {
                bgPending.delete(id);
                cb(performance.now());
            }, 16);
            bgPending.set(id, timer);
            return id;
        };

        window.cancelAnimationFrame = function (id) {
            if (!bgPending.has(id)) return _caf(id);
            clearTimeout(bgPending.get(id));
            bgPending.delete(id);
        };
    }

    onOptionsAvailable(() => { if (opts.keep_alive) keepAlive(); });
})();
