from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .service import DemoError, MAX_BYTES, ROOT, RecognitionService, decode_image

HERE = Path(__file__).resolve().parent
ModelId = Literal['B0', 'B1', 'B2']
logger = logging.getLogger(__name__)


class RenameBody(BaseModel):
    display_name: str


def create_app(runtime: Path | None = None, seed_gallery: Path | None = None):
    api = FastAPI(title='Face ID Lab — B0–B2 LFW', version='1.0.0')
    service = RecognitionService(runtime or Path(os.environ.get('WEB_DEMO_DATA_DIR', HERE / 'runtime')),
                                 seed_gallery if seed_gallery is not None else ROOT / 'data/raw/webcam/s1_dang_ky')
    api.state.service = service

    @api.exception_handler(DemoError)
    async def demo_error(request: Request, error: DemoError):
        return JSONResponse(status_code=error.status, content={'detail': {'code': error.code, 'message': error.message}})

    @api.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        return JSONResponse(status_code=422, content={'detail': {'code': 'validation_error', 'message': 'Thiếu trường bắt buộc hoặc giá trị không hợp lệ.'}})

    @api.exception_handler(Exception)
    async def unexpected(request: Request, error: Exception):
        logger.exception('Lỗi xử lý %s', request.url.path)
        return JSONResponse(status_code=500, content={'detail': {'code': 'internal_error', 'message': 'Máy chủ xử lý thất bại. Xem log terminal và thử lại.'}})

    async def image_from(upload: UploadFile):
        try:
            if upload.content_type not in {'image/jpeg', 'image/png'}:
                raise DemoError('unsupported_image', 'Chỉ nhận ảnh JPEG hoặc PNG.')
            return await run_in_threadpool(decode_image, await upload.read(MAX_BYTES + 1))
        finally:
            await upload.close()

    @api.get('/api/health')
    def health():
        return {'status': 'ok', 'pipeline': 'LFW B0–B2', 'device': service.device}

    @api.get('/api/models')
    def models():
        with service.lock:
            return {'models': service.models()}

    @api.post('/api/predict')
    async def predict(image: Annotated[UploadFile, File()], model_id: Annotated[ModelId, Form()]):
        decoded = await image_from(image)
        return await run_in_threadpool(service.predict, model_id, decoded)

    @api.get('/api/gallery')
    def gallery():
        with service.lock:
            return service.gallery_info()

    @api.post('/api/gallery', status_code=201)
    async def register(person_id: Annotated[str, Form()], display_name: Annotated[str, Form()],
                       images: Annotated[list[UploadFile], File()]):
        try:
            if not 3 <= len(images) <= 10:
                raise DemoError('invalid_photo_count', 'Cần 3–10 ảnh của cùng một người.')
            decoded = [await image_from(image) for image in images]
            return await run_in_threadpool(service.register, person_id, display_name, decoded)
        finally:
            for image in images:
                await image.close()

    @api.patch('/api/gallery/{person_id}')
    def rename(person_id: str, body: RenameBody):
        with service.lock:
            service.gallery.rename(person_id, body.display_name)
            return service.gallery_info()

    @api.delete('/api/gallery/{person_id}')
    def remove(person_id: str):
        with service.lock:
            service.gallery.remove(person_id)
            return service.gallery_info()

    @api.get('/api/gallery/{person_id}/photo')
    def photo(person_id: str):
        with service.lock:
            files = service.gallery.files(person_id)
            if not files:
                raise DemoError('photo_not_found', 'Người này chưa có ảnh.', 404)
            return FileResponse(files[0], headers={'Cache-Control': 'no-store'})

    @api.get('/', include_in_schema=False)
    def index():
        return FileResponse(HERE / 'index.html')

    api.mount('/static', StaticFiles(directory=HERE / 'static'), name='static')
    return api


app = create_app()
