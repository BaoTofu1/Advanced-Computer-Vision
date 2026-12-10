from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
import torch

ROOT = Path(__file__).resolve().parents[1]
LADDER_DIR = ROOT / 'ban_giao_nhom/cai_tien_B0_B3'
sys.path.insert(0, str(LADDER_DIR))
from cai_tien import FaceAligner, LadderRecognizer  # noqa: E402

MODEL_IDS = ('B0', 'B1', 'B2')
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}
MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 12_000_000
ID_PATTERN = re.compile(r'[A-Z][A-Z0-9_-]{1,31}\Z')


class DemoError(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def valid_id(value: str) -> str:
    if not ID_PATTERN.fullmatch(value):
        raise DemoError('invalid_identity', 'Mã gồm 2–32 ký tự: chữ in hoa, số, dấu gạch ngang hoặc gạch dưới; bắt đầu bằng chữ.')
    return value


def valid_name(value: str) -> str:
    value = value.strip()
    if not value or len(value) > 80 or any(ord(c) < 32 for c in value):
        raise DemoError('invalid_name', 'Tên hiển thị cần có 1–80 ký tự.')
    return value


def decode_image(payload: bytes) -> Image.Image:
    if not payload:
        raise DemoError('empty_file', 'Bạn chưa chọn ảnh.')
    if len(payload) > MAX_BYTES:
        raise DemoError('file_too_large', 'Mỗi ảnh cần nhỏ hơn hoặc bằng 5 MB.')
    try:
        with Image.open(io.BytesIO(payload)) as source:
            if source.format not in {'JPEG', 'PNG'}:
                raise DemoError('unsupported_image', 'Chỉ nhận ảnh JPEG hoặc PNG.')
            if source.width * source.height > MAX_PIXELS:
                raise DemoError('image_too_large', 'Ảnh cần có tối đa 12 megapixel.')
            source.load()
            image = ImageOps.exif_transpose(source)
            if image.mode == 'RGBA' or 'transparency' in image.info:
                rgba = image.convert('RGBA')
                image = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba)
            return image.convert('RGB').copy()
    except DemoError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise DemoError('invalid_image', 'Không đọc được ảnh. Hãy chọn JPEG hoặc PNG hợp lệ.') from exc


def data_url(image: Image.Image | np.ndarray) -> str:
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    stream = io.BytesIO()
    image.save(stream, 'JPEG', quality=88)
    return 'data:image/jpeg;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')


class GalleryStore:
    """Gallery riêng của web; ảnh thu thập gốc chỉ được đọc để nhập lần đầu."""

    def __init__(self, runtime: Path, seed: Path | None):
        self.runtime = runtime.resolve()
        self.active = self.runtime / 'gallery'
        self.archive = self.runtime / 'archive'
        self.active.mkdir(parents=True, exist_ok=True)
        marker = self.runtime / 'seeded.json'
        if not marker.exists():
            imported = []
            if seed and seed.is_dir():
                for folder in sorted(seed.iterdir()):
                    if not folder.is_dir() or not ID_PATTERN.fullmatch(folder.name):
                        continue
                    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
                    if files and not (self.active / folder.name).exists():
                        target = self.active / folder.name
                        target.mkdir()
                        for file in files:
                            shutil.copy2(file, target / file.name)
                        self._write_meta(target, folder.name)
                        imported.append(folder.name)
            marker.write_text(json.dumps({'source': str(seed), 'imported': imported}, ensure_ascii=False), encoding='utf-8')

    @staticmethod
    def _write_meta(folder: Path, name: str):
        temp = folder / 'person.tmp'
        temp.write_text(json.dumps({'display_name': name}, ensure_ascii=False), encoding='utf-8')
        os.replace(temp, folder / 'person.json')

    def folder(self, identity: str) -> Path:
        path = (self.active / valid_id(identity)).resolve()
        if not path.is_relative_to(self.active.resolve()):
            raise DemoError('invalid_identity', 'Mã người không hợp lệ.')
        return path

    def files(self, identity: str) -> list[Path]:
        folder = self.folder(identity)
        if not folder.is_dir():
            raise DemoError('person_not_found', 'Không tìm thấy người đăng ký.', 404)
        return sorted(p for p in folder.iterdir() if p.is_file() and not p.is_symlink() and p.suffix.lower() in IMAGE_SUFFIXES)

    def people(self) -> list[dict]:
        result = []
        for folder in sorted(self.active.iterdir()):
            if not folder.is_dir() or folder.is_symlink() or not ID_PATTERN.fullmatch(folder.name):
                continue
            files = self.files(folder.name)
            if not files:
                continue
            meta = folder / 'person.json'
            name = json.loads(meta.read_text(encoding='utf-8'))['display_name'] if meta.exists() else folder.name
            result.append({'id': folder.name, 'display_name': name, 'image_count': len(files),
                           'photo_url': f'/api/gallery/{folder.name}/photo'})
        return result

    def revision(self) -> str:
        records = []
        for person in self.people():
            records.append((person['id'], person['display_name']))
            for path in self.files(person['id']):
                stat = path.stat()
                records.append((path.relative_to(self.active).as_posix(), stat.st_size, stat.st_mtime_ns))
        return hashlib.sha256(repr(records).encode()).hexdigest()[:20]

    def create(self, identity: str, name: str, images: list[Image.Image]):
        target = self.folder(identity)
        if target.exists():
            raise DemoError('identity_exists', f'Mã {identity} đã có ảnh. Người mới cần một mã riêng.', 409)
        stage = self.runtime / ('staging-' + uuid4().hex)
        stage.mkdir()
        try:
            for index, image in enumerate(images, 1):
                image.save(stage / f'register_{index:02d}.jpg', 'JPEG', quality=95)
            self._write_meta(stage, name)
            stage.rename(target)
        except Exception:
            # stage is a generated child of this runtime, never a source-data path.
            if stage.resolve().is_relative_to(self.runtime) and stage.exists():
                shutil.rmtree(stage)
            raise

    def rename(self, identity: str, name: str):
        self.files(identity)
        self._write_meta(self.folder(identity), valid_name(name))

    def remove(self, identity: str):
        self.files(identity)
        source = self.folder(identity)
        self.archive.mkdir(exist_ok=True)
        target = (self.archive / f'{identity}-{uuid4().hex}').resolve()
        if not source.is_relative_to(self.runtime) or not target.is_relative_to(self.runtime):
            raise DemoError('invalid_path', 'Đường dẫn gallery không hợp lệ.')
        source.rename(target)  # giữ ảnh để có thể khôi phục, chỉ bỏ khỏi gallery hoạt động


class RecognitionService:
    def __init__(self, runtime: Path, seed: Path | None):
        self.lock = threading.RLock()
        self.gallery = GalleryStore(runtime, seed)
        self.rec: LadderRecognizer | None = None
        self.aligner: FaceAligner | None = None
        self.enrolled_revision: str | None = None
        self.device = os.environ.get('WEB_DEMO_DEVICE', 'cpu')
        torch.set_num_threads(max(1, min(16, int(os.environ.get('WEB_DEMO_THREADS', '4')))))
        self.model_lock = json.loads((LADDER_DIR / 'khoa_cau_hinh_B0_B3.json').read_text(encoding='utf-8'))
        self.thresholds = {m: self.model_lock['systems'][m]['threshold'] for m in MODEL_IDS}
        self.threshold_source = 'dev LFW'
        webcam = ROOT / 'ban_giao_nhom/demo/nguong_webcam.json'
        if webcam.exists():
            values = json.loads(webcam.read_text(encoding='utf-8')).get('thresholds', {})
            if all(isinstance(values.get(m), (int, float)) and np.isfinite(values[m]) and -1 <= values[m] <= 1 for m in MODEL_IDS):
                self.thresholds = {m: float(values[m]) for m in MODEL_IDS}
                self.threshold_source = 'webcam phiên 2'
        self._verified_weight = None

    def models(self) -> list[dict]:
        cached = Path(torch.hub.get_dir()).parent / 'checkpoints/20180402-114759-vggface2.pt'
        weight = LADDER_DIR / 'checkpoints/B1_LFW_mask_encoder.pt'
        ready = weight.is_file()
        if ready:
            signature = (weight.stat().st_mtime_ns, weight.stat().st_size)
            if self._verified_weight != signature:
                ready = hashlib.sha256(weight.read_bytes()).hexdigest() == self.model_lock['models']['B1_LFW_mask_encoder']
                if ready:
                    self._verified_weight = signature
        titles = {'B0': 'FaceNet gốc', 'B1': 'Fine-tune LFW', 'B2': 'Thêm template che mặt'}
        descriptions = {'B0': 'FaceNet pretrained VGGFace2.', 'B1': 'Fine-tune trên ảnh LFW có khẩu trang và kính giả.',
                        'B2': 'Cùng encoder B1, thêm template rõ mặt, khẩu trang và kính.'}
        return [{'id': m, 'title': titles[m], 'description': descriptions[m],
                 'ready': cached.is_file() if m == 'B0' else ready,
                 'loaded': bool(self.rec and ('B0' if m == 'B0' else 'B1') in self.rec._facenet),
                 'threshold': self.thresholds[m], 'threshold_source': self.threshold_source,
                 'message': None if (cached.is_file() if m == 'B0' else ready) else 'Thiếu weights hoặc weights không khớp. Xem hướng dẫn web_demo/README.md.'}
                for m in MODEL_IDS]

    def gallery_info(self):
        people = self.gallery.people()
        n = 1
        ids = {p['id'] for p in people}
        while f'W{n:02d}' in ids:
            n += 1
        return {'people': people, 'person_count': len(people), 'image_count': sum(p['image_count'] for p in people),
                'revision': self.gallery.revision(), 'suggested_id': f'W{n:02d}'}

    def _align(self):
        if self.aligner is None:
            self.aligner = FaceAligner(self.device)
        return self.aligner

    def _recognizer(self, model_id: str):
        if model_id not in MODEL_IDS:
            raise DemoError('invalid_model', 'Chỉ hỗ trợ B0, B1 và B2.')
        if not next(m for m in self.models() if m['id'] == model_id)['ready']:
            raise DemoError('model_unavailable', 'Model chưa sẵn sàng. Kiểm tra weights theo README.', 503)
        if self.rec is None:
            self.rec = LadderRecognizer(model_id, device=self.device, root=ROOT, thresholds=self.thresholds, aligner=self._align())
        elif self.rec.system != model_id:
            self.rec.set_system(model_id)
        revision = self.gallery.revision()
        if self.enrolled_revision != revision:
            people = {p['id']: [decode_image(f.read_bytes()) for f in self.gallery.files(p['id'])] for p in self.gallery.people()}
            report = self.rec.enroll(people)
            invalid = [r for r in report if r['status'] != 'one_face']
            if invalid:
                self.rec = None
                raise DemoError('invalid_gallery', 'Gallery có ảnh không thấy đúng một mặt. Kiểm tra người: ' + ', '.join(sorted({r['person'] for r in invalid})), 503)
            self.enrolled_revision = revision
        return self.rec

    def register(self, identity: str, name: str, images: list[Image.Image]):
        with self.lock:
            identity, name = valid_id(identity), valid_name(name)
            if self.gallery.folder(identity).exists():
                raise DemoError('identity_exists', f'Mã {identity} đã có ảnh. Hãy dùng mã mới cho người khác.', 409)
            if not 3 <= len(images) <= 10:
                raise DemoError('invalid_photo_count', 'Cần 3–10 ảnh của cùng một người.')
            for i, image in enumerate(images, 1):
                status = self._align().detect(image)['status'] if min(image.size) >= 20 else 'fallback'
                if status != 'one_face':
                    raise DemoError('invalid_registration_photo', f'Ảnh thứ {i} cần thấy đúng một khuôn mặt. Chưa lưu ảnh nào của lần đăng ký này.')
            self.gallery.create(identity, name, images)
            return self.gallery_info()

    def predict(self, model_id: str, image: Image.Image):
        with self.lock:
            started = time.perf_counter()
            rec = self._recognizer(model_id)
            # MTCNN không có image-pyramid scale hợp lệ dưới min_face_size=20.
            result = rec.identify(image) if min(image.size) >= 20 else {
                'status': 'no_face', 'name': '', 'box': None, 'boxes': [], 'score': float('nan')}
            status = {'recognized': 'match'}.get(result['status'], result['status'])
            person = next((p for p in self.gallery.people() if p['id'] == result['name']), None)
            name = person['display_name'] if person else None
            box = [int(round(v)) for v in result['box']] if result['box'] else None
            annotated = image.copy()
            draw = ImageDraw.Draw(annotated)
            color = '#149477' if status == 'match' else '#ce8435'
            if box:
                draw.rectangle(box, outline=color, width=3)
                try:
                    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', max(16, image.height // 30))
                except OSError:
                    font = ImageFont.load_default()
                label = result['name'] if status == 'match' else 'Unknown'
                draw.text((max(0, box[0]), max(0, box[1] - 25)), label, fill=color, font=font,
                          stroke_width=1, stroke_fill='white')
            for many in result['boxes']:
                draw.rectangle(many, outline='#ce8435', width=3)
            score = result['score'] if np.isfinite(result['score']) else None
            messages = {'match': 'Ảnh tham chiếu thuộc đúng mã người được nhận diện.',
                        'unknown': 'Không đủ độ tương đồng với người đã đăng ký.',
                        'no_face': 'Không phát hiện khuôn mặt trong ảnh.',
                        'multiple_faces': 'Khung hình có nhiều khuôn mặt. Hãy để một người trong khung.',
                        'empty_gallery': 'Chưa có người đăng ký. Hãy thêm người vào gallery.'}
            return {'status': status, 'name': name, 'person_id': result['name'] if status == 'match' else None,
                    'cosine_score': score, 'model_used': model_id, 'threshold': rec.threshold,
                    'threshold_source': self.threshold_source, 'bbox': box,
                    'annotated_image': data_url(annotated),
                    'reference_image': data_url(rec.reference(result['name'])) if status == 'match' else None,
                    'gallery_revision': self.enrolled_revision, 'processing_ms': (time.perf_counter() - started) * 1000,
                    'message': messages[status]}
