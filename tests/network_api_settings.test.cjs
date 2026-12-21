const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const readScript = name => fs.readFileSync(path.join(__dirname, '../static/js', name), 'utf8');

test('network key and access mode are separate actions, with rotation confirmation', async () => {
    const source = readScript('settings.js');
    const requests = [];
    let confirmed = false;
    const keyPanel = {hidden: true};
    const keyInput = {value: '', select() { this.selected = true; }};
    const mode = {value: 'trusted_network'};
    const controls = {disabled: true, dataset: {}};
    const elements = {'network-api-controls': controls, 'network-api-mode': mode,
        'network-api-status': {}, 'network-api-rotate': {}, 'network-api-key-output': keyPanel,
        'network-api-new-key': keyInput};
    const context = vm.createContext({document: {getElementById: id => elements[id]},
        window: {confirm: () => confirmed}, engineManagementHeaders: () => ({}),
        fetch: async (url, options) => {
            const payload = JSON.parse(options.body);
            requests.push(payload);
            return {ok: true, json: async () => ({success: true, mode: payload.mode, can_manage: true,
                key_configured: payload.action !== 'status', ...(payload.action === 'rotate_key' && {api_key: 'new-key'})})};
        }});
    vm.runInContext(source.slice(source.indexOf('async function updateNetworkApiSettings'),
        source.indexOf('// Setup event listeners')), context);

    await context.updateNetworkApiSettings();
    assert.equal(controls.disabled, false);
    await context.updateNetworkApiSettings('rotate_key');
    assert.equal(keyPanel.hidden, false);
    assert.equal(keyInput.value, 'new-key');
    assert.equal(keyInput.selected, true);
    assert.equal(mode.value, 'trusted_network');
    await context.updateNetworkApiSettings('rotate_key');
    assert.equal(requests.length, 2);
    mode.value = 'key_required';
    await context.updateNetworkApiSettings('save_mode');
    assert.equal(controls.dataset.mode, 'key_required');
    mode.value = 'trusted_network';
    await context.updateNetworkApiSettings('save_mode');
    assert.equal(requests.length, 3);
    confirmed = true;
    await context.updateNetworkApiSettings('save_mode');
    assert.equal(requests[3].mode, 'trusted_network');
});

test('the expired session banner does not replay a blocked write', async () => {
    const banner = {hidden: true};
    const requests = [];
    const origin = 'http://studio.test';
    const window = {fetch: async (url, options) => {
        requests.push({url, options});
        const denied = options?.method === 'POST';
        return {url: new URL(url, origin).href, ok: !denied,
            headers: {get: () => denied ? 'key-required' : null}};
    }};
    vm.runInNewContext(readScript('api-access.js'), {window, document: {getElementById: () => banner},
        URL, location: {origin}});
    await window.fetch('/api/generate', {method: 'POST'});
    assert.equal(banner.hidden, false);
    assert.equal(requests.length, 1);
    await window.fetch('/api/system/status');
    assert.equal(banner.hidden, true);
    assert.equal(requests.length, 2);
});
