# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** GoTea6 (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** L3B (ghi đúng mã level/lớp do coach công bố, áp dụng cả L3 và L4)
- **Link repo nhóm:** https://github.com/phuthaitran/K5-L3B-Track3-Day25-GoTea6-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Trần Phú Thái | 2A202604001 | Infra & Sweep Lead | A |
| 2 | Đặng Khắc Hoàng Minh | 2A202604082 | Data & Probe Lead | B |
| 3 | Quách Ngọc Huy | 2A202603956 | Core Pipeline Lead | Phạm vi C: `geometry.py`, `overlay.py`, `pipeline.py` (`enforce_consistency`); chạy `main` và `overlays`; báo cáo mục 7 (ca chữ viết tay). Ngoài phạm vi C: hỗ trợ viết `probe.py`, `sweep.py`, `prompts.py`, `converter.py` (có AI hỗ trợ) |
| 4 | Trần Thị Hồng Gấm | 2A202603967 | Stress Test & QA Lead | D |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## QuachNgocHuy-2A202603956

- Vai trò: Core Pipeline Lead (C)
- Phần đã làm (file / commit):
  - `src/lab25/geometry.py` (`iou`, `box_errors`, `prediction_errors`, `wilson_ci`), `src/lab25/overlay.py` (`norm1000_to_pixels`, `draw_overlay`), `src/lab25/pipeline.py` (`enforce_consistency`): commit `4cd4c5e`.
  - Chạy `python src/run_lab.py main` và `overlays` trên endpoint Qwen3-VL-4B: `predictions_main.jsonl`, `overlays/main_*.png` và các trace stage `main` trong `raw_traces.jsonl` (lần chạy đầu ở commit `6a71f5c`; hai lần chạy lại sau khi thêm `evidence_hint` cho `main_inv_01` và `main_pod_01`).
  - Báo cáo mục 7 (ca chữ viết tay `main_pod_01`, trace `53792c10142c4abd`) và các số liệu của lần chạy `main` ở mục 4.
  - Ngoài phạm vi C, trong commit `72664a4`: viết hộ mã `probe.py`, `sweep.py`, `prompts.py` (`DEFENDED_SYSTEM_PROMPT`), `submission/converter.py`. Có dùng AI hỗ trợ viết code; thành viên phụ trách phần đó (A, B, D) cần đọc và tự giải thích được phần của mình.
- Điều đã hiểu được: Decision đúng chưa chứng minh bằng chứng đúng. `main_pod_01` APPROVE đúng và rationale nhắc đúng chữ ký, nhưng box là cả tờ phiếu (IoU 0.125), nên IoU và Decision phải đo riêng. `enforce_consistency` biến box hỏng hoặc decision lạ thành ABSTAIN thay vì để lọt một prediction sai schema. Với N=3, Wilson CI rất rộng (ví dụ 2/3 có CI [0.21, 0.94]) nên tỉ lệ chỉ mang tính minh hoạ. `raw_traces.jsonl` chỉ ghi nối thêm: chạy lại `main` thì trace mới nối tiếp chứ không sửa trace cũ.
- Khó khăn và cách xử lý: model khoanh số tiền hoặc cả tờ phiếu thay vì đúng vùng gold. Với hoá đơn, `evidence_hint` nêu rõ cần khoanh cả nhãn TOTAL đã nâng IoU từ 0.16 lên 0.64; với chữ ký, hai cách mô tả hint không đổi được kết quả nên mình ghi nhận đó là giới hạn của model 4B thay vì sửa tay box. Khi review overlay còn phát hiện gold box ban đầu của hoá đơn khoanh trượt trường TOTAL, nên phải đo lại và sửa gold trước khi chạy.
