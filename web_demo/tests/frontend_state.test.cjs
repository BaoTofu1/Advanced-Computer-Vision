// Kiểm logic frontend bằng DOM/media giả lập, không thay cho QA camera/trình duyệt thật.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
const code = fs.readFileSync(path.join(root, 'static/js/app.js'), 'utf8');
const ids = [...html.matchAll(/id="([^"]+)"/g)].map(m => m[1]);
assert.equal(new Set(ids).size, ids.length, 'HTML IDs must be unique');
assert.ok(!html.slice(html.indexOf('<body>')).includes('?'), 'HTML must preserve Vietnamese text');

class Element {
  constructor(id = '') {
    Object.assign(this, {id, children: [], attributes: {}, style: {}, handlers: {}, className: '',
      textContent: '', hidden: false, disabled: false, value: '', open: false, videoWidth: 640,
      videoHeight: 480, readyState: 4, srcObject: null});
    this.classList = {
      add: n => { this.className += ` ${n}`; },
      remove: n => { this.className = this.className.split(' ').filter(x => x !== n).join(' '); },
      toggle: (n, yes) => yes ? this.classList.add(n) : this.classList.remove(n),
    };
  }
  setAttribute(k, v) { this.attributes[k] = v; }
  removeAttribute(k) { delete this.attributes[k]; if (k === 'src') this.src = ''; }
  replaceChildren(...items) { this.children = items; }
  append(...items) { this.children.push(...items); }
  addEventListener(event, fn) { this.handlers[event] = fn; }
  click() { return this.onclick?.({stopPropagation() {}}); }
  reset() {}
  showModal() { this.open = true; }
  close() { this.open = false; }
  play() { return Promise.resolve(); }
  getContext() { return {translate() {}, scale() {}, drawImage() {}}; }
  toBlob(callback) { callback(new Blob(['frame'], {type: 'image/jpeg'})); }
}
const elements = Object.fromEntries(ids.map(id => [id, new Element(id)]));
elements['api-status'].lastElementChild = new Element();
const timers = new Map(), pending = [], revoked = [];
let timerId = 0, urlId = 0, denied = false, offline = false;
let gallery = {person_count: 2, image_count: 10, revision: 'v1', suggested_id: 'W03', people: [
  {id: 'W01', display_name: 'W01', image_count: 5, photo_url: '/api/gallery/W01/photo'},
  {id: 'W02', display_name: 'W02', image_count: 5, photo_url: '/api/gallery/W02/photo'},
]};
const track = {stops: 0, stop() { this.stops++; }};
const stream = {getTracks: () => [track]};
const response = (data, ok = true, status = 200) => ({ok, status, json: async () => data});
const context = vm.createContext({
  document: {getElementById: id => { assert.ok(elements[id], `Unbound ID: ${id}`); return elements[id]; }, createElement: () => new Element()},
  window: {addEventListener() {}, prompt: () => null, confirm: () => false},
  navigator: {mediaDevices: {getUserMedia: async () => { if (denied) { const e = new Error('denied'); e.name = 'NotAllowedError'; throw e; } return stream; }}},
  AbortController, Blob, File, console,
  FormData: class {constructor() {this.items = [];} append(...item) {this.items.push(item);}},
  URL: {createObjectURL: () => `blob:${++urlId}`, revokeObjectURL: url => revoked.push(url)},
  createImageBitmap: async file => ({width: file.width || 160, height: file.height || 160, close() {}}),
  setTimeout: (fn, delay) => {timers.set(++timerId, {fn, delay}); return timerId;},
  clearTimeout: id => timers.delete(id),
  fetch: async (url, options = {}) => {
    if (offline) throw new Error('offline');
    if (url === '/api/predict') return new Promise(resolve => pending.push({resolve, options}));
    if (url === '/api/models') return response({models: ['B0', 'B1', 'B2'].map(id => ({id, title: id, description: id, ready: true, threshold: .68, threshold_source: 'dev LFW'}))});
    if (url === '/api/gallery' && options.method === 'POST') {
      const id = options.body.items.find(([key]) => key === 'person_id')[1];
      gallery = {...gallery, revision: 'v2', person_count: 3, image_count: 13, suggested_id: 'W04', people: [...gallery.people, {id, display_name: id, image_count: 3, photo_url: `/api/gallery/${id}/photo`}]};
    }
    return response(gallery);
  },
});
const state = () => vm.runInContext('S', context);
const flush = () => new Promise(resolve => setImmediate(resolve));
const file = (more = {}) => ({name: 'face.jpg', type: 'image/jpeg', size: 1024, ...more});
const fixture = (status = 'match') => ({status, model_used: 'B2', person_id: status === 'match' ? 'W02' : null,
  name: 'W02', cosine_score: status === 'no_face' ? null : .87, threshold: .68, threshold_source: 'dev LFW',
  annotated_image: 'data:image/jpeg;base64,frame', reference_image: status === 'match' ? 'data:image/jpeg;base64,ref-W02' : null,
  processing_ms: 100, gallery_revision: gallery.revision, message: ''});

(async () => {
  vm.runInContext(code, context); await flush();
  assert.equal(state().modelId, 'B2');
  assert.equal(elements['gallery-list'].children.length, 2);
  await context.acceptFile(file());
  assert.equal(elements['recognize-button'].disabled, false);
  await context.acceptFile(file({width: 4000, height: 3001}));
  assert.match(elements['upload-error'].textContent, /12 megapixel/);

  const obsolete = context.predict(file());
  const oldRequest = pending.at(-1);
  elements['reset-button'].click();
  assert.equal(oldRequest.options.signal.aborted, true);
  oldRequest.resolve(response(fixture())); await obsolete;
  assert.equal(elements['result-content'].hidden, true);
  for (const status of ['match', 'unknown', 'no_face', 'multiple_faces', 'empty_gallery']) {
    const request = context.predict(file()); pending.at(-1).resolve(response(fixture(status))); await request;
    assert.equal(elements['reference-block'].hidden, status !== 'match');
    if (status !== 'match') assert.equal(elements['reference-image'].src, '');
  }
  denied = true; context.setMode('camera');
  assert.equal(await context.startCamera(), false);
  assert.match(elements['camera-status'].textContent, /camera/);
  assert.equal(state().stream, null);
  denied = false; assert.equal(await context.startCamera(), true);
  elements['recognize-button'].click(); await flush();
  assert.equal(state().live, true);
  const active = pending.at(-1);
  assert.equal(active.options.body.items.find(([key]) => key === 'model_id')[1], 'B2');
  const count = pending.length;
  active.resolve(response(fixture())); await flush();
  assert.equal(pending.length, count, 'Live frames must wait for the next timer');
  assert.equal([...timers.values()].filter(t => t.delay === 180).length, 1);
  elements['recognize-button'].click();
  assert.equal(state().live, false);
  context.stopCamera(); assert.ok(track.stops > 0);

  context.openRegister();
  assert.equal(elements['person-id'].value, 'W03');
  await context.addPhotos([file(), file(), file()]);
  assert.equal(elements['save-register'].disabled, false);
  elements['person-id'].value = 'W01';
  await context.saveRegister({preventDefault() {}});
  assert.match(elements['register-error'].textContent, /tồn tại/);
  elements['person-id'].value = 'W03'; elements['person-name'].value = 'W03';
  await context.saveRegister({preventDefault() {}});
  assert.equal(elements['register-dialog'].open, false);
  assert.equal(state().gallery.person_count, 3);
  assert.equal(state().photos.length, 0);
  assert.ok(revoked.length >= 3);

  offline = true; await context.loadModels();
  assert.equal(elements['recognize-button'].disabled, true);
  offline = false; await context.loadModels();
  assert.equal(state().online, true);
  console.log('PASS: HTML bindings/UTF-8; upload pixel guard; reset abort/stale response; five result states/reference clearing; camera denial/start/stop; sequential live frames; registration duplicate guard/save/cleanup; API retry.');
})().catch(error => {console.error(error); process.exitCode = 1;});
