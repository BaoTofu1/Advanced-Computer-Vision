"""Kiểm tra API với model thật, dùng gallery tạm; không sửa ảnh thu thập gốc."""
import base64
import io
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
from PIL import Image, ImageOps

from web_demo.app import create_app
from web_demo.service import ROOT


def jpeg(image):
    output = io.BytesIO()
    image.save(output, 'JPEG', quality=95)
    return output.getvalue()


class WebIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='cv-web-test-')
        cls.app = create_app(Path(cls.temp.name) / 'runtime', ROOT / 'data/raw/webcam/s1_dang_ky')
        cls.client = TestClient(cls.app)
        cls.photos = {}
        for identity in ('W01', 'W02'):
            path = sorted((ROOT / f'data/raw/webcam/s1_dang_ky/{identity}').glob('*.jpg'))[0]
            cls.photos[identity] = path.read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.app.state.service.rec = None
        cls.temp.cleanup()

    def predict(self, payload, model='B2'):
        return self.client.post('/api/predict', data={'model_id': model}, files={'image': ('query.jpg', payload, 'image/jpeg')})

    def register(self, identity, photos):
        return self.client.post('/api/gallery', data={'person_id': identity, 'display_name': 'Người thử'},
                                files=[('images', (f'{i}.jpg', p, 'image/jpeg')) for i, p in enumerate(photos)])

    def test_01_models_and_static(self):
        self.assertEqual(self.client.get('/').status_code, 200)
        self.assertEqual(self.client.get('/static/js/app.js').status_code, 200)
        self.assertEqual(self.client.get('/api/health').status_code, 200)
        models = self.client.get('/api/models').json()['models']
        self.assertEqual([m['id'] for m in models], ['B0', 'B1', 'B2'])
        self.assertTrue(all(m['ready'] for m in models))
        gallery = self.client.get('/api/gallery').json()
        self.assertEqual(gallery['person_count'], 2)
        self.assertEqual(gallery['image_count'], 10)

    def test_02_real_models_and_reference_ownership(self):
        references = {}
        for model in ('B0', 'B1', 'B2'):
            for identity, photo in self.photos.items():
                with self.subTest(model=model, identity=identity):
                    image = ImageOps.mirror(Image.open(io.BytesIO(photo)).convert('RGB'))
                    response = self.predict(jpeg(image), model)
                    self.assertEqual(response.status_code, 200, response.text[:300])
                    data = response.json()
                    self.assertEqual(data['status'], 'match')
                    self.assertEqual(data['person_id'], identity)
                    self.assertEqual(data['model_used'], model)
                    self.assertTrue(data['reference_image'].startswith('data:image/jpeg;base64,'))
                    reference = data['reference_image']
                    if identity in references:
                        self.assertEqual(references[identity], reference)
                    references[identity] = reference
                    Image.open(io.BytesIO(base64.b64decode(reference.split(',')[1]))).verify()
        self.assertNotEqual(references['W01'], references['W02'])

    def test_03_invalid_inputs_and_no_face(self):
        blank = jpeg(Image.new('RGB', (640, 480), 'white'))
        response = self.predict(blank)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['status'], 'no_face')
        self.assertIsNone(response.json()['reference_image'])
        self.assertIsNone(response.json()['cosine_score'])
        self.assertEqual(self.predict(b'not an image').status_code, 400)
        self.assertEqual(self.predict(b'x' * (5 * 1024 * 1024 + 1)).status_code, 400)
        self.assertEqual(self.predict(self.photos['W01'], 'B3').status_code, 422)
        self.assertEqual(self.client.get('/api/gallery/NOTFOUND/photo').status_code, 404)
        huge = io.BytesIO()
        Image.new('RGB', (4000, 3001), 'white').save(huge, 'PNG')
        self.assertEqual(self.predict(huge.getvalue()).status_code, 400)
        tiny = self.predict(jpeg(Image.new('RGB', (8, 8), 'white')))
        self.assertEqual(tiny.status_code, 200)
        self.assertEqual(tiny.json()['status'], 'no_face')

    def test_04_registration_is_atomic_and_identity_is_unique(self):
        before = self.client.get('/api/gallery').json()['revision']
        self.assertEqual(self.register('W01', [self.photos['W01']] * 3).status_code, 409)
        self.assertEqual(self.register('../OUT', [self.photos['W01']] * 3).status_code, 400)
        self.assertEqual(self.register('W03', [self.photos['W01']] * 2).status_code, 400)
        blank = jpeg(Image.new('RGB', (640, 480), 'white'))
        bad = self.register('W03', [self.photos['W01']] * 2 + [blank])
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(bad.json()['detail']['code'], 'invalid_registration_photo')
        self.assertEqual(self.client.get('/api/gallery').json()['revision'], before)
        self.assertFalse((self.app.state.service.gallery.active / 'W03').exists())
        tiny = jpeg(Image.new('RGB', (8, 8), 'white'))
        self.assertEqual(self.register('W03', [tiny] * 3).status_code, 400)

    def test_05_gallery_create_rename_archive_and_reload(self):
        response = self.register('W03', [self.photos['W02']] * 3)
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()['person_count'], 3)
        self.assertEqual(self.register('W03', [self.photos['W02']] * 3).status_code, 409)
        response = self.client.patch('/api/gallery/W03', json={'display_name': 'Tên mới'})
        self.assertEqual(next(p for p in response.json()['people'] if p['id'] == 'W03')['display_name'], 'Tên mới')
        self.assertEqual(self.client.get('/api/gallery/W03/photo').status_code, 200)
        response = self.client.delete('/api/gallery/W03')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['person_count'], 2)
        self.assertTrue(list(self.app.state.service.gallery.archive.glob('W03-*')))
        result = self.predict(self.photos['W02']).json()
        self.assertEqual(result['person_id'], 'W02')
        self.assertEqual(result['gallery_revision'], response.json()['revision'])

    def test_06_multiple_faces_and_unknown(self):
        # Hai crop của người đã đăng ký, ở hai vị trí riêng biệt trong khung.
        service = self.app.state.service
        service._recognizer('B2')
        face = Image.fromarray(service.rec.reference('W01')).resize((160, 160))
        image = Image.new('RGB', (420, 220), 'white')
        image.paste(face, (20, 30)); image.paste(face, (240, 30))
        result = self.predict(jpeg(image))
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['status'], 'multiple_faces')
        self.assertIsNone(result.json()['reference_image'])
        # Loại W02 khỏi gallery tạm để kiểm một người thật chưa đăng ký.
        self.assertEqual(self.client.delete('/api/gallery/W02').status_code, 200)
        result = self.predict(self.photos['W02'])
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['status'], 'unknown')
        self.assertIsNone(result.json()['reference_image'])
        self.assertEqual(self.client.delete('/api/gallery/W01').status_code, 200)
        result = self.predict(self.photos['W02'])
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['status'], 'empty_gallery')
        self.assertIsNone(result.json()['reference_image'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
