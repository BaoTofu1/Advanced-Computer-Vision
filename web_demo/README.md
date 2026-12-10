# Web demo Face ID Lab — B0/B1/B2 mới

FastAPI và HTML/CSS/JavaScript, tích hợp pipeline `ban_giao_nhom/cai_tien_B0_B3/cai_tien.py`. Giao diện được phát triển từ `Old/Demo`; model, tiền xử lý và gallery thuộc bản mới. Chạy local trên máy có Python, không cần train lại hoặc tải DigiFace/LFW.

## Chạy trên máy hiện tại

Mở PowerShell tại thư mục gốc `Advanced-Computer-Vision-main` chứa `ban_giao_nhom` và chạy:

```powershell
.\start_web.ps1
```

Mở **http://127.0.0.1:8001** bằng Chrome hoặc Edge. Giữ terminal mở; Ctrl+C để dừng. Nếu PowerShell không chạy file `.ps1`, dùng lệnh trực tiếp, không cần thay đổi execution policy:

```powershell
& 'C:\Users\ASUS\cv-demo-venv\Scripts\python.exe' -B -X utf8 -m uvicorn web_demo.app:app --host 127.0.0.1 --port 8001
```

Cổng khác: `.\start_web.ps1 -Port 8002`. Python nằm ở đường dẫn ngắn để tránh lỗi cài PyTorch do giới hạn đường dẫn Windows. Không dùng `.venv` cũ bị cài thiếu trong thư mục dự án.

## Các luồng sử dụng

- **Tải ảnh lên:** chọn/kéo một JPEG hoặc PNG, chọn B0/B1/B2, bấm Nhận diện. Hiển thị khung mặt, mã/tên, điểm cosine, ngưỡng, thời gian và ảnh đăng ký đúng mã được nhận diện. Ảnh query được xử lý trong RAM.
- **Webcam trực tiếp:** chọn tab Webcam, Bật camera và cho phép trình duyệt dùng camera, rồi Bắt đầu nhận diện. Trình duyệt gửi từng ảnh JPEG tối đa cạnh 640 px, chỉ gửi yêu cầu tiếp theo khi yêu cầu trước đã xong. Dừng nhận diện sẽ dừng gửi ảnh; Tắt camera sẽ giải phóng camera. Nguồn camera là thiết bị mở trình duyệt, không phải `cv2.VideoCapture` của server.
- **Đăng ký người mới:** chọn mã riêng (web gợi ý W03 sau W01/W02), tên hiển thị, chọn 3–10 ảnh hoặc chụp bằng webcam trong hộp đăng ký. Bấm Lưu đăng ký. API kiểm tất cả ảnh có đúng một mặt trước khi lưu; nếu có ảnh lỗi thì không lưu lượt đăng ký đó. Mã trùng trả lỗi 409.
- **Gallery:** xem số ảnh từng người, đổi tên hiển thị hoặc bỏ người khỏi gallery. Ảnh bỏ đăng ký được chuyển sang archive để có thể khôi phục. Gallery trong bộ nhớ tự nạp lại sau thay đổi; không cần khởi động server.

Camera trình duyệt cần localhost hoặc HTTPS. Khi chuyển lên máy chủ khác, cần triển khai HTTPS. Không chạy cùng lúc ứng dụng webcam desktop và webcam trình duyệt nếu thiết bị không cho dùng camera chung.

## Weights và ngưỡng

| Hệ thống | Nguồn |
|---|---|
| B0 | FaceNet pretrained VGGFace2 trong cache torch của tài khoản chạy server |
| B1 | `ban_giao_nhom/cai_tien_B0_B3/checkpoints/B1_LFW_mask_encoder.pt` |
| B2 | Cùng encoder B1, bổ sung template rõ mặt/khẩu trang/kính |

Ảnh được MTCNN tìm mặt, crop 160×160, chuẩn hóa và trích embedding đúng theo `LadderRecognizer`. B1/B2 ở web là nhánh LFW, không phải hai checkpoint DigiFace trong `Old/Demo`. Ngưỡng lấy từ `khoa_cau_hinh_B0_B3.json`, hoặc từ `demo/nguong_webcam.json` nếu có đủ giá trị hợp lệ. B3 chưa nằm trong phạm vi web này.

## Gallery của web

Lần chạy đầu, web **sao chép** gallery đã tách đúng W01/W02 từ `data/raw/webcam/s1_dang_ky` vào `web_demo/runtime/gallery`. Web không sửa ảnh hay nhật ký thu thập gốc. Mỗi người có thư mục và `person.json` riêng. Marker `runtime/seeded.json` ngăn nhập lại tự động sau khi người dùng đã bỏ đăng ký.

```text
web_demo/runtime/
  gallery/W01/           ảnh và person.json đang hoạt động
  gallery/W02/
  archive/               ảnh người đã bỏ đăng ký
  seeded.json            nguồn nhập lần đầu
```

Các file runtime được bỏ qua trong `.gitignore`. Dữ liệu lưu bền qua lần khởi động server tiếp theo. Ảnh chụp thêm bằng công cụ desktop sau lần nhập đầu chưa tự thêm vào web; đăng ký mới trực tiếp trong web hoặc chủ động chuẩn bị lại gallery khi server đã dừng.

## Cài môi trường trên máy khác

Dùng Python 3.11, môi trường có đường dẫn ngắn:

```powershell
py -3.11 -m venv "$env:USERPROFILE\cv-demo-venv"
$demoPython = "$env:USERPROFILE\cv-demo-venv\Scripts\python.exe"
& $demoPython -m pip install --upgrade pip
& $demoPython -m pip install --no-deps torch==2.2.2+cpu torchvision==0.17.2+cpu --index-url https://download.pytorch.org/whl/cpu
& $demoPython -m pip install -r web_demo/requirements.txt
& $demoPython -m pip check
& $demoPython -X utf8 -c "import sys; sys.path.insert(0,'ban_giao_nhom/huan_luyen'); from tai_model import load_encoder; load_encoder('B0',device='cpu')"
```

Lệnh cuối tải và kiểm weights B0 (~107 MB) nếu chưa có. B1/B2 dùng checkpoint có sẵn trong repo. Mặc định chạy CPU; đặt `WEB_DEMO_DEVICE=cuda:0` nếu dùng môi trường PyTorch CUDA tương thích. `WEB_DEMO_DATA_DIR` đổi nơi lưu gallery; `WEB_DEMO_THREADS` chọn 1–16 thread CPU.

## API và kiểm tra

Swagger: http://127.0.0.1:8001/docs

| API | Công dụng |
|---|---|
| GET `/api/health`, GET `/api/models` | Trạng thái và model |
| POST `/api/predict` | Multipart `image`, `model_id=B0/B1/B2` |
| GET `/api/gallery` | Danh sách, số ảnh, revision và mã gợi ý |
| POST `/api/gallery` | Multipart `person_id`, `display_name`, 3–10 `images` |
| PATCH `/api/gallery/{id}` | JSON `display_name` |
| DELETE `/api/gallery/{id}` | Chuyển người sang archive |
| GET `/api/gallery/{id}/photo` | Ảnh đăng ký của mã đó |

Kiểm tra model/API bằng gallery tạm, không sửa gallery thật:

```powershell
& 'C:\Users\ASUS\cv-demo-venv\Scripts\python.exe' -m pip install httpx==0.28.1
& 'C:\Users\ASUS\cv-demo-venv\Scripts\python.exe' -B -X utf8 -m unittest discover -s web_demo/tests -v
node --check web_demo/static/js/app.js
node web_demo/tests/frontend_state.test.cjs
```

Các ca known dùng ảnh đăng ký để kiểm đúng luồng và ảnh tham chiếu, không phải phép đo accuracy độc lập. Độ chính xác thực tế và ngưỡng webcam vẫn cần đánh giá bằng người/ảnh riêng. Hệ thống xử lý một người mỗi khung, chưa có chống giả mạo.

## Kiểm chứng ngày 23/11/2026

Đã kiểm API với weights thật của B0/B1/B2 và gallery W01/W02: đúng mã và đúng ảnh tham chiếu. Bộ kiểm tra dùng runtime tạm bao gồm đăng ký, mã trùng, không lưu lượt đăng ký có ảnh lỗi, đổi tên, bỏ đăng ký/archiving, nạp lại gallery, ảnh quá nhỏ/quá lớn, không mặt, nhiều mặt và người chưa đăng ký. HTTP thực tế qua Uvicorn cũng đã kiểm hai người trên cả ba model.

Frontend đã kiểm bằng DOM/media giả lập: các ID HTML, chữ tiếng Việt, reset/hủy request, bỏ phản hồi cũ, các trạng thái kết quả, giải phóng ảnh tham chiếu, camera bị từ chối, bật/tắt camera, gửi khung liên tiếp có chờ và luồng đăng ký. **Chưa xác nhận trực quan/responsive và camera thật trong trình duyệt:** công cụ Computer Use dừng vì không xác định được URL Chrome đủ chắc chắn. Các kiểm tra giả lập không thay cho bước thử này.
