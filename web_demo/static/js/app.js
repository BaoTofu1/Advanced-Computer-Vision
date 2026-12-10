"use strict";
const $ = (id) => document.getElementById(id);
const MAX_BYTES = 5 * 1024 * 1024;
const S = { models: [], modelId: "B2", mode: "upload", online: false, file: null, url: null,
  fileVersion: 0, request: null, stream: null, cameraVersion: 0, cameraPending: false,
  live: false, frameTimer: null, gallery: null, galleryBusy: false,
  photos: [], registerBusy: false, registerVersion: 0, toastTimer: null };

function toast(message, success = false) {
  $("toast").textContent = message;
  $("toast").className = `toast is-visible${success ? " is-success" : ""}`;
  clearTimeout(S.toastTimer);
  S.toastTimer = setTimeout(() => $("toast").classList.remove("is-visible"), 5000);
}
function errorAt(id, message = "") { $(id).textContent = message; $(id).hidden = !message; }
async function api(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(data?.detail?.message || `Yêu cầu thất bại (HTTP ${response.status}).`);
  if (!data) throw new Error("Không đọc được phản hồi từ máy chủ.");
  return data;
}
function model() { return S.models.find((m) => m.id === S.modelId); }
function updateControls() {
  const ready = S.online && model()?.ready;
  const busy = Boolean(S.request);
  $("model-select").disabled = !S.online || busy;
  $("refresh-models").disabled = busy;
  $("hero-model").textContent = model() ? `${S.modelId} · ${model().title}` : "Chưa kết nối";
  $("hero-model-status").textContent = ready ? "Sẵn sàng nhận diện" : "Kiểm tra kết nối và weights";
  $("hero-pulse").classList.toggle("is-ready", Boolean(ready));
  $("readiness-banner").classList.toggle("is-ready", Boolean(ready));
  $("readiness-title").textContent = ready ? "Sẵn sàng với gallery của bạn" : "Chưa sẵn sàng nhận diện";
  $("readiness-message").textContent = ready
    ? `${S.gallery?.person_count ?? 0} người đã đăng ký · Ngưỡng ${model().threshold.toFixed(3)} (${model().threshold_source})`
    : model()?.message || "Kiểm tra máy chủ và nhấn Kiểm tra lại.";
  $("model-help").textContent = model()?.description || "Chọn hệ thống để nhận diện.";
  $("api-status").className = `connection-pill ${S.online ? "is-online" : "is-offline"}`;
  $("api-status").lastElementChild.textContent = S.online ? "API đã kết nối" : "Chưa kết nối API";
  $("recognize-button").disabled = !ready || (S.mode === "upload" ? !S.file || busy : !S.stream || (busy && !S.live));
  $("recognize-label").textContent = S.mode === "camera"
    ? S.live ? "Dừng nhận diện" : "Bắt đầu nhận diện"
    : busy ? "Đang nhận diện…" : "Nhận diện";
  $("recognize-spinner").hidden = !busy;
  $("result-panel").setAttribute("aria-busy", String(busy));
  $("live-chip").hidden = !S.live;
  $("camera-toggle").disabled = S.cameraPending;
  $("camera-toggle").textContent = S.cameraPending ? "Đang mở camera…" : S.stream ? "Tắt camera" : "Bật camera";
  $("capture-upload").disabled = !S.stream || busy;
  $("camera-placeholder").hidden = Boolean(S.stream);
  $("reload-gallery").disabled = S.galleryBusy;
  $("add-person").disabled = !S.online || S.galleryBusy;
}
function clearResult() {
  $("result-content").hidden = true;
  $("result-empty").hidden = false;
  $("result-empty-title").textContent = "Sẵn sàng phân tích";
  $("result-empty-message").textContent = "Chọn ảnh hoặc mở webcam để xem kết quả.";
  $("result-state").textContent = "CHƯA CÓ KẾT QUẢ";
  $("result-state").className = "result-state";
  $("reference-image").removeAttribute("src");
  $("reference-block").hidden = true;
}
function cancelPrediction() {
  S.request?.controller.abort();
  S.request = null;
  updateControls();
}
function stopLive(cancel = true) {
  S.live = false;
  clearTimeout(S.frameTimer);
  if (cancel && S.request?.live) cancelPrediction();
  updateControls();
}
function renderResult(result) {
  const labels = {
    match: ["ĐÃ NHẬN DIỆN", "is-match", "Khớp danh tính"],
    unknown: ["UNKNOWN", "is-unknown", "Chưa khớp gallery"],
    no_face: ["KHÔNG THẤY MẶT", "is-no-face", "Không phát hiện khuôn mặt"],
    multiple_faces: ["NHIỀU KHUÔN MẶT", "is-multiple-faces", "Cần một người trong khung"],
    empty_gallery: ["GALLERY TRỐNG", "is-empty-gallery", "Hãy đăng ký người trước"],
  };
  if (!labels[result.status]) throw new Error("Trạng thái nhận diện không hợp lệ.");
  const [label, cls, badge] = labels[result.status];
  $("result-empty").hidden = true;
  $("result-content").hidden = false;
  $("bbox-overlay").hidden = true;
  $("result-image").src = result.annotated_image;
  $("result-state").textContent = label;
  $("result-state").className = `result-state ${cls}`;
  $("match-badge").textContent = badge;
  $("match-badge").className = `match-badge ${cls}`;
  $("result-model").textContent = result.model_used;
  $("result-name").textContent = result.status === "match"
    ? result.name === result.person_id ? result.name : `${result.name} · ${result.person_id}`
    : result.status === "unknown" ? "Unknown" : "—";
  const hasScore = typeof result.cosine_score === "number" && Number.isFinite(result.cosine_score);
  $("score-value").textContent = hasScore ? result.cosine_score.toFixed(4) : "—";
  $("score-meter").hidden = !hasScore;
  $("score-meter").setAttribute("aria-valuenow", String(hasScore ? result.cosine_score : 0));
  $("score-meter").setAttribute("aria-valuetext", hasScore ? result.cosine_score.toFixed(4) : "Chưa có điểm");
  $("score-bar").style.width = hasScore ? `${(Math.max(-1, Math.min(1, result.cosine_score)) + 1) * 50}%` : "0%";
  $("threshold-label").textContent = `Ngưỡng: ${result.threshold.toFixed(4)} · ${result.threshold_source}`;
  $("processing-time").textContent = `${Math.round(result.processing_ms)} ms`;
  $("reference-block").hidden = result.status !== "match" || !result.reference_image;
  if (result.status === "match" && result.reference_image) $("reference-image").src = result.reference_image;
  else $("reference-image").removeAttribute("src");
  $("result-message").textContent = result.message;
}
async function predict(file, live = false) {
  if (S.request || (live && !S.live)) return;
  const request = { controller: new AbortController(), modelId: S.modelId, live, timedOut: false };
  S.request = request;
  if (!live) {
    clearResult();
    $("result-empty-title").textContent = "Đang nhận diện…";
    $("result-empty-message").textContent = "Lần đầu có thể lâu hơn khi nạp model và gallery.";
  }
  errorAt("upload-error");
  updateControls();
  const body = new FormData();
  body.append("image", file);
  body.append("model_id", request.modelId);
  const timeout = setTimeout(() => { request.timedOut = true; request.controller.abort(); }, 180000);
  try {
    const result = await api("/api/predict", { method: "POST", body, signal: request.controller.signal });
    if (S.request !== request || result.model_used !== S.modelId) return;
    if (S.gallery && result.gallery_revision !== S.gallery.revision) {
      stopLive(false);
      await loadGallery();
      clearResult();
      toast("Gallery đã thay đổi. Hãy nhận diện lại.");
      return;
    }
    renderResult(result);
    if (live) $("camera-status").textContent = `Đang nhận diện · ${Math.round(result.processing_ms)} ms/khung · ${result.model_used}`;
  } catch (error) {
    if (S.request !== request) return;
    stopLive(false);
    const message = request.timedOut ? "Quá thời gian nhận diện. Hãy thử lại." : error.message || "Không kết nối được máy chủ.";
    errorAt("upload-error", message);
    clearResult();
    $("result-empty-title").textContent = "Chưa xử lý được ảnh";
    $("result-empty-message").textContent = message;
    toast(message);
  } finally {
    clearTimeout(timeout);
    const wasCurrent = S.request === request;
    if (wasCurrent) S.request = null;
    updateControls();
    if (wasCurrent && S.live && S.stream && S.mode === "camera") {
      clearTimeout(S.frameTimer);
      S.frameTimer = setTimeout(processFrame, 180);
    }
  }
}

async function validateFile(file) {
  if (!["image/jpeg", "image/png"].includes(file.type)) throw new Error("Chỉ nhận ảnh JPEG hoặc PNG.");
  if (!file.size || file.size > MAX_BYTES) throw new Error("Mỗi ảnh cần có dung lượng từ 1 byte đến 5 MB.");
  const bitmap = await createImageBitmap(file).catch(() => { throw new Error("Không đọc được ảnh."); });
  const tooLarge = bitmap.width * bitmap.height > 12000000;
  bitmap.close();
  if (tooLarge) throw new Error("Ảnh cần có tối đa 12 megapixel.");
}
function clearFile() {
  S.fileVersion++;
  cancelPrediction();
  if (S.url) URL.revokeObjectURL(S.url);
  S.file = null; S.url = null;
  $("file-input").value = "";
  $("preview-image").removeAttribute("src");
  $("preview-wrap").hidden = true;
  $("empty-upload").hidden = false;
  $("change-image").hidden = true;
  $("file-name").textContent = "Chưa chọn ảnh";
  $("file-size").textContent = "";
  errorAt("upload-error");
  updateControls();
}
async function acceptFile(file) {
  if (!file) return;
  const revision = ++S.fileVersion;
  cancelPrediction();
  errorAt("upload-error");
  try {
    await validateFile(file);
    if (revision !== S.fileVersion) return;
    setMode("upload");
    if (S.url) URL.revokeObjectURL(S.url);
    S.file = file; S.url = URL.createObjectURL(file);
    $("preview-image").src = S.url;
    $("preview-wrap").hidden = false;
    $("empty-upload").hidden = true;
    $("change-image").hidden = false;
    $("file-name").textContent = file.name;
    $("file-size").textContent = `${(file.size / 1024).toFixed(0)} KB`;
    clearResult();
  } catch (error) {
    if (revision === S.fileVersion) errorAt("upload-error", error.message);
  }
  updateControls();
}
function setMode(mode) {
  if (S.mode !== mode) { cancelPrediction(); clearResult(); }
  S.mode = mode;
  if (mode === "upload") stopCamera();
  $("upload-tab").setAttribute("aria-selected", String(mode === "upload"));
  $("camera-tab").setAttribute("aria-selected", String(mode === "camera"));
  $("upload-source").hidden = mode !== "upload";
  $("camera-source").hidden = mode !== "camera";
  errorAt("upload-error");
  updateControls();
}

function stopCamera() {
  ++S.cameraVersion;
  S.cameraPending = false;
  stopLive();
  S.stream?.getTracks().forEach((track) => track.stop());
  S.stream = null;
  $("camera-video").srcObject = null;
  $("register-video").srcObject = null;
  $("camera-status").textContent = "Camera đã tắt.";
  updateControls();
}
async function startCamera() {
  if (S.stream) return true;
  if (S.cameraPending) return false;
  const revision = ++S.cameraVersion;
  S.cameraPending = true;
  updateControls();
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("Hãy mở web bằng Chrome/Edge tại localhost hoặc HTTPS để sử dụng camera.");
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false });
    if (revision !== S.cameraVersion) { stream.getTracks().forEach((t) => t.stop()); return false; }
    S.stream = stream;
    for (const id of ["camera-video", "register-video"]) {
      $(id).srcObject = stream;
      await $(id).play();
    }
    $("camera-status").textContent = "Camera đang xem trước. Bấm Bắt đầu nhận diện để gửi khung hình.";
    return true;
  } catch (error) {
    if (revision !== S.cameraVersion) return false;
    stopCamera();
    const message = error.name === "NotAllowedError" ? "Quyền camera bị từ chối. Hãy cho phép camera trong trình duyệt."
      : error.name === "NotFoundError" ? "Không tìm thấy webcam trên thiết bị."
        : error.name === "NotReadableError" ? "Không mở được webcam. Hãy đóng ứng dụng đang sử dụng camera." : error.message;
    $("camera-status").textContent = message;
    errorAt("register-error", $("register-dialog").open ? message : "");
    toast(message);
    return false;
  } finally {
    if (revision === S.cameraVersion) S.cameraPending = false;
    updateControls();
  }
}
async function cameraFile(video) {
  if (!S.stream || !video.videoWidth || video.readyState < 2) throw new Error("Camera chưa có hình. Hãy chờ rồi chụp lại.");
  const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  const context = canvas.getContext("2d");
  context.translate(canvas.width, 0); context.scale(-1, 1);
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
  if (!blob) throw new Error("Chưa chụp được khung hình.");
  return new File([blob], `webcam-${Date.now()}.jpg`, { type: "image/jpeg" });
}
async function processFrame() {
  if (!S.live || !S.stream || S.mode !== "camera") return;
  if (S.request) { S.frameTimer = setTimeout(processFrame, 180); return; }
  try { await predict(await cameraFile($("camera-video")), true); }
  catch (error) { stopLive(); toast(error.message); }
}

async function loadModels() {
  try {
    const data = await api("/api/models");
    S.models = data.models;
    S.online = true;
    if (!model()?.ready) S.modelId = S.models.find((m) => m.ready)?.id || "B2";
    $("model-select").replaceChildren(...S.models.map((m) => {
      const option = document.createElement("option");
      option.value = m.id; option.textContent = `${m.id} · ${m.title}${m.ready ? "" : " (chưa sẵn sàng)"}`;
      option.disabled = !m.ready; return option;
    }));
    $("model-select").value = S.modelId;
  } catch (error) { S.online = false; toast(error.message); }
  updateControls();
}
function setGallery(data) {
  if (S.gallery && S.gallery.revision !== data.revision) { stopLive(); cancelPrediction(); clearResult(); }
  S.gallery = data;
  $("gallery-summary").textContent = `${data.person_count} người · ${data.image_count} ảnh đăng ký`;
  const list = $("gallery-list");
  list.replaceChildren();
  if (!data.people.length) {
    const empty = document.createElement("p"); empty.className = "gallery-empty";
    empty.textContent = "Chưa có ai trong gallery. Đăng ký người đầu tiên để bắt đầu."; list.append(empty);
  }
  for (const person of data.people) {
    const card = document.createElement("article"); card.className = "person-card";
    const photo = document.createElement("img"); photo.src = person.photo_url; photo.alt = `Ảnh đăng ký ${person.id}`; photo.loading = "lazy";
    const copy = document.createElement("div"); copy.className = "person-copy";
    const name = document.createElement("strong"); name.textContent = person.display_name;
    const meta = document.createElement("small"); meta.textContent = `${person.id} · ${person.image_count} ảnh`;
    const actions = document.createElement("div"); actions.className = "person-actions";
    const rename = document.createElement("button"); rename.type = "button"; rename.textContent = "Đổi tên"; rename.setAttribute("aria-label", `Đổi tên ${person.id}`);
    rename.onclick = () => renamePerson(person);
    const remove = document.createElement("button"); remove.type = "button"; remove.className = "danger"; remove.textContent = "Bỏ đăng ký"; remove.setAttribute("aria-label", `Bỏ đăng ký ${person.id}`);
    remove.onclick = () => removePerson(person);
    actions.append(rename, remove); copy.append(name, meta, actions); card.append(photo, copy); list.append(card);
  }
  updateControls();
}
async function loadGallery() {
  try { setGallery(await api("/api/gallery")); errorAt("gallery-error"); }
  catch (error) { errorAt("gallery-error", error.message); }
}
async function mutateGallery(url, options) {
  if (S.galleryBusy) return;
  S.galleryBusy = true; stopLive(); cancelPrediction(); updateControls();
  try { setGallery(await api(url, options)); errorAt("gallery-error"); return true; }
  catch (error) { errorAt("gallery-error", error.message); return false; }
  finally { S.galleryBusy = false; updateControls(); }
}
async function renamePerson(person) {
  if (S.galleryBusy) return;
  const name = window.prompt(`Tên hiển thị cho ${person.id}:`, person.display_name);
  if (name === null || !name.trim() || name === person.display_name) return;
  await mutateGallery(`/api/gallery/${person.id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ display_name: name.trim() }) });
}
async function removePerson(person) {
  if (S.galleryBusy || !window.confirm(`Bỏ ${person.display_name} (${person.id}) khỏi gallery nhận diện?`)) return;
  await mutateGallery(`/api/gallery/${person.id}`, { method: "DELETE" });
}

function updatePhotos() {
  $("register-count").textContent = `${S.photos.length} / 10 ảnh`;
  const list = $("register-photos"); list.replaceChildren();
  S.photos.forEach((photo, i) => {
    const figure = document.createElement("figure");
    const image = document.createElement("img"); image.src = photo.url; image.alt = `Ảnh đăng ký thứ ${i + 1}`;
    const remove = document.createElement("button"); remove.type = "button"; remove.textContent = "×"; remove.disabled = S.registerBusy;
    remove.setAttribute("aria-label", `Bỏ ảnh thứ ${i + 1}`);
    remove.onclick = () => { URL.revokeObjectURL(photo.url); S.photos.splice(i, 1); updatePhotos(); };
    figure.append(image, remove); list.append(figure);
  });
  $("save-register").disabled = S.registerBusy || S.photos.length < 3;
  $("save-register").textContent = S.registerBusy ? "Đang kiểm tra và lưu…" : "Lưu đăng ký";
  for (const id of ["person-id", "person-name", "register-files", "register-camera", "register-capture", "close-register", "cancel-register"]) $(id).disabled = S.registerBusy;
}
async function addPhotos(files) {
  if (S.registerBusy) return;
  const revision = S.registerVersion;
  errorAt("register-error");
  try {
    if (S.photos.length + files.length > 10) throw new Error("Mỗi người đăng ký tối đa 10 ảnh.");
    for (const file of files) await validateFile(file);
    if (revision !== S.registerVersion || !$("register-dialog").open) return;
    if (S.photos.length + files.length > 10) throw new Error("Đã đủ 10 ảnh đăng ký.");
    S.photos.push(...files.map((file) => ({ file, url: URL.createObjectURL(file) })));
    updatePhotos();
  } catch (error) { if (revision === S.registerVersion) errorAt("register-error", error.message); }
}
function closeRegister() {
  if (S.registerBusy) return;
  ++S.registerVersion;
  stopCamera();
  S.photos.forEach((p) => URL.revokeObjectURL(p.url)); S.photos = [];
  $("register-dialog").close(); updatePhotos();
}
function openRegister() {
  stopLive(); cancelPrediction();
  ++S.registerVersion;
  $("register-form").reset();
  $("person-id").value = S.gallery?.suggested_id || "W01";
  $("person-name").value = $("person-id").value;
  $("register-camera-wrap").hidden = true;
  errorAt("register-error"); updatePhotos();
  $("register-dialog").showModal();
}
async function saveRegister(event) {
  event.preventDefault();
  if (S.registerBusy || S.photos.length < 3) return;
  const identity = $("person-id").value.trim();
  if (S.gallery?.people.some((p) => p.id === identity)) { errorAt("register-error", "Mã đã tồn tại. Hãy dùng mã riêng cho người mới."); return; }
  const body = new FormData();
  body.append("person_id", identity); body.append("display_name", $("person-name").value.trim());
  S.photos.forEach((p) => body.append("images", p.file));
  S.registerBusy = true; updatePhotos(); errorAt("register-error");
  try {
    const result = await api("/api/gallery", { method: "POST", body });
    setGallery(result);
    S.registerBusy = false; closeRegister();
    toast(`Đã đăng ký ${identity}. Gallery đã được cập nhật.`, true);
  } catch (error) { errorAt("register-error", error.message); }
  finally { S.registerBusy = false; updatePhotos(); }
}

$("upload-tab").onclick = () => setMode("upload");
$("camera-tab").onclick = () => setMode("camera");
for (const id of ["browse-button", "change-image"]) $(id).onclick = (event) => { event.stopPropagation(); $("file-input").click(); };
$("dropzone").onclick = (event) => { if (!event.target.closest("button,input")) $("file-input").click(); };
$("file-input").onchange = () => acceptFile($("file-input").files[0]);
for (const name of ["dragenter", "dragover"]) $("dropzone").addEventListener(name, (event) => { event.preventDefault(); $("dropzone").classList.add("is-dragover"); });
for (const name of ["dragleave", "drop"]) $("dropzone").addEventListener(name, (event) => { event.preventDefault(); $("dropzone").classList.remove("is-dragover"); });
$("dropzone").addEventListener("drop", (event) => {
  const files = Array.from(event.dataTransfer?.files || []);
  if (files.length > 1) errorAt("upload-error", "Mỗi lần nhận diện một ảnh."); else acceptFile(files[0]);
});
$("remove-image").onclick = (event) => { event.stopPropagation(); clearFile(); clearResult(); };
$("reset-button").onclick = () => { stopCamera(); clearFile(); clearResult(); };
$("recognize-button").onclick = () => {
  if (S.mode === "upload") { if (S.file) predict(S.file); }
  else if (S.live) stopLive();
  else if (S.stream) { S.live = true; updateControls(); processFrame(); }
};
$("model-select").onchange = () => { stopLive(); cancelPrediction(); S.modelId = $("model-select").value; clearResult(); updateControls(); };
$("refresh-models").onclick = async () => { stopLive(); await loadModels(); await loadGallery(); };
$("camera-toggle").onclick = () => S.stream ? stopCamera() : startCamera();
$("capture-upload").onclick = async () => { try { await acceptFile(await cameraFile($("camera-video"))); } catch (error) { toast(error.message); } };
$("reload-gallery").onclick = () => { stopLive(); loadGallery(); };
$("add-person").onclick = openRegister;
$("close-register").onclick = closeRegister;
$("cancel-register").onclick = closeRegister;
$("register-dialog").addEventListener("cancel", (event) => { event.preventDefault(); closeRegister(); });
$("register-files").onchange = () => { addPhotos(Array.from($("register-files").files)); $("register-files").value = ""; };
$("register-camera").onclick = async () => {
  $("register-camera-wrap").hidden = false;
  await startCamera();
};
$("register-capture").onclick = async () => { try { await addPhotos([await cameraFile($("register-video"))]); } catch (error) { errorAt("register-error", error.message); } };
$("register-form").onsubmit = saveRegister;
$("person-id").addEventListener("input", () => { $("person-id").value = $("person-id").value.toUpperCase(); });
window.addEventListener("beforeunload", () => { stopCamera(); cancelPrediction(); if (S.url) URL.revokeObjectURL(S.url); S.photos.forEach((p) => URL.revokeObjectURL(p.url)); });
clearResult();
Promise.all([loadModels(), loadGallery()]).then(updateControls);
