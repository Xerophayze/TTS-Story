const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

test('LAN settings require acknowledgment and save without retaining the password', async () => {
    const source = fs.readFileSync(path.join(__dirname, '../static/js/settings.js'), 'utf8');
    const controls = {
        'lan-access-enabled': {checked: true},
        'lan-access-acknowledge': {checked: false},
        'lan-access-password': {value: 'example-password-123'},
        'lan-access-clear-password': {checked: false},
        'lan-access-status': {textContent: ''},
        'lan-access-save': {disabled: false},
    };
    let calls = 0, payload;
    const context = vm.createContext({document: {getElementById: id => controls[id]},
        fetch: async (_url, options) => { calls++; payload = JSON.parse(options.body);
            return {ok: true, json: async () => ({success: true, password_configured: true})}; }});
    vm.runInContext(source.slice(source.indexOf('async function loadLanAccessSettings()'),
        source.indexOf('// Setup event listeners')), context);
    await context.saveLanAccessSettings();
    assert.equal(calls, 0);
    assert.match(controls['lan-access-status'].textContent, /acknowledge/i);
    controls['lan-access-acknowledge'].checked = true;
    await context.saveLanAccessSettings();
    assert.equal(calls, 1);
    assert.equal(payload.enabled, true);
    assert.equal(payload.acknowledge_risks, true);
    assert.equal(controls['lan-access-password'].value, '');
    assert.match(controls['lan-access-status'].textContent, /restart/i);
});
