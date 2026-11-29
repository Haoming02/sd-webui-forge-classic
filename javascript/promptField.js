(function () {
    function shushTextfield() {
        const IDs = [
            "txt2img_prompt",
            "txt2img_neg_prompt",
            "img2img_prompt",
            "img2img_neg_prompt",
            "hires_prompt",
            "hires_neg_prompt",
        ];

        for (const id of IDs) {
            const textArea = document.getElementById(id)?.querySelector("textarea");
            if (textArea == null) continue;

            textArea.setAttribute("autocorrect", "off");
            textArea.setAttribute("autocapitalize", "off");
            textArea.setAttribute("autocomplete", "off");
            textArea.setAttribute("spellcheck", false);
        }
    }

    function setupPasteSafeGuard() {
        for (const tab of ["txt2img", "img2img"]) {
            const textArea = document.getElementById(`${tab}_neg_prompt`)?.querySelector("textarea");
            const toolsRow = document.getElementById(`${tab}_tools`);
            const pasteBtn = toolsRow?.querySelector("#paste");
            if (textArea == null || pasteBtn == null) continue;

            const sync = () => {
                pasteBtn.disabled = Boolean(opts.paste_safe_guard && textArea.value.trim().length > 0);
            };

            if (!textArea.dataset.pasteGuardBound) {
                textArea.dataset.pasteGuardBound = "1";
                textArea.addEventListener("input", sync);
                textArea.addEventListener("change", sync);
                toolsRow.addEventListener("pointerenter", sync);
            }
            sync();
        }
    }

    onOptionsAvailable(() => {
        if (opts.no_spellcheck) shushTextfield();
        setupPasteSafeGuard();
    });
    onOptionsChanged(setupPasteSafeGuard);
})();
