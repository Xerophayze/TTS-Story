/* An expired session should not reload a user's open manuscript or replay writes. */
(() => {
    const nativeFetch = window.fetch;
    window.fetch = async (...args) => {
        const response = await nativeFetch.apply(window, args);
        const status = response.headers.get('X-TTS-Story-API-Access');
        const banner = document.getElementById('network-api-expired');
        if (banner && status === 'key-required' && response.url && new URL(response.url).origin === location.origin) {
            banner.hidden = false;
        } else if (banner && !banner.hidden && response.ok && response.url) {
            const url = new URL(response.url);
            if (url.origin === location.origin && url.pathname.startsWith('/api/') && url.pathname !== '/api/access/session') {
                banner.hidden = true;
            }
        }
        return response;
    };
})();
