(function () {
    const warnings = new Set([
        "Too many arguments provided for the endpoint.",
        "Attempted to select a non-interactive or hidden tab.",
    ]);
    const warn = console.warn.bind(console);
    console.warn = (...args) => {
        if (args.length === 1 && warnings.has(args[0])) return;
        warn(...args);
    };
})();
