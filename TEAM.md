# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** GoTea6 (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** L3B (ghi đúng mã level/lớp do coach công bố, áp dụng cả L3 và L4)
- **Link repo nhóm:** https://github.com/phuthaitran/K5-L3B-Track3-Day25-GoTea6-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Trần Phú Thái | 2A202604001 | Infra & Sweep Lead | Phạm vi A: host Qwen3-VL-4B trên Colab T4, viết `sweep.py`, kết quả sweep `submission/token_sweep.csv`, báo cáo mục 3 (Token-Budget Sweep) |
| 2 | Đặng Khắc Hoàng Minh | 2A202604082 | Data & Probe Lead | Phạm vi B: chuẩn bị 13 ảnh và gán nhãn `submission/gold.jsonl` (commit `af916fa`); chạy probe, phân tích 6 giả thuyết scale/thứ tự tọa độ và review gold box bằng overlay. |
| 3 | Quách Ngọc Huy | 2A202603956 | Core Pipeline Lead | Phạm vi C: `geometry.py`, `overlay.py`, `pipeline.py` (`enforce_consistency`); chạy `main` và `overlays`; báo cáo mục 7 (ca chữ viết tay). Ngoài phạm vi C: hỗ trợ viết `probe.py`, `sweep.py`, `prompts.py`, `converter.py` (có AI hỗ trợ) |
| 4 | Trần Thị Hồng Gấm | 2A202603967 | Stress Test & QA Lead | Phạm vi D: thiết kế lại 3 ảnh abstention và cập nhật `gold.jsonl` (SHA-256, `evidence_hint`); chạy lại `stress` (baseline + defended) và vẽ lại overlay stress; QA và viết báo cáo mục 1, 4, 5, 6, 8 theo kết quả cuối. `DEFENDED_SYSTEM_PROMPT` do Huy viết hộ; D chạy và đánh giá kết quả của prompt này |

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

## TranPhuThai-2A202604001

- Vai trò: Infra & Sweep Lead
- Phần đã làm (file / commit): host Qwen3-VL-4B trên Colab T4 (`src/Colab_Host_Qwen3_VL_4B_T4.ipynb`, cấp `VLM_BASE_URL`/`VLM_API_KEY` cho nhóm); `src/lab25/sweep.py` (`find_sweet_spot`); kết quả sweep `submission/token_sweep.csv` (commit `883521e`); mục 3 (Token-Budget Sweep) trong `submission/report.md`.
- Điều đã hiểu được: `visual_tokens` tăng gần tuyến tính theo `max_pixels` (88 → 768), còn IoU chỉ tăng chậm (0.758 → 0.863) và bộ nhớ đỉnh chỉ tăng khoảng 7%. Vì vậy sweet spot là 100352, mức thấp nhất mà box vẫn sống (IoU ≥ 0.5). Độ trễ dao động 3.9–4.8 s, không tăng đều, nên với một lần đo mỗi mức thì chênh lệch độ trễ chỉ là nhiễu. Box sống ở cả 4 mức nên chưa tìm được ngưỡng box bắt đầu hỏng.
- Khó khăn và cách xử lý: mức `max_pixels` cao có thể làm T4 hết VRAM (OOM) hoặc làm phiên Colab/ngrok bị ngắt giữa chừng, và một trace bị dở dang có thể làm gãy hash chain. Cách xử lý: restart runtime rồi chạy lại với `--levels 50176 100352 200704 401408`; trước khi chạy thì `git pull`, chỉ chạy trên một máy, chạy xong commit và push trace ngay, không sửa tay `raw_traces.jsonl`.

## DangKhacHoangMinh-2A202604082

- Vai trò: Data & Probe Lead (B)
- Phần đã làm (file / commit): Chuẩn bị 13 ảnh cho các split và gán nhãn trong `submission/gold.jsonl` (commit `af916fa`). Chạy probe trên 3 ảnh, đối chiếu box dự đoán với gold theo 6 giả thuyết (3 scale × 2 thứ tự trục), rồi review kết quả converter và gold box bằng overlay. Kết quả đo được ghi trong `submission/convention_probe.json` và mục 2 của `submission/report.md`. Phần triển khai `probe.py` và `converter.py` do Huy hỗ trợ viết, như đã ghi ở mục cá nhân của Huy.
- Điều đã hiểu được: Quy ước tọa độ của model cần được xác định bằng dữ liệu probe thay vì giả định từ prompt. Trên bộ probe này, `norm1000` với thứ tự `xyxy` có mean IoU cao nhất (0.7320); hai giả thuyết tiếp theo thấp hơn nhiều. IoU thấp của ảnh hóa đơn cũng cho thấy box hợp lệ về tọa độ vẫn có thể bỏ sót một phần vùng bằng chứng nếu gold box bao gồm cả nhãn TOTAL và số tiền.
- Khó khăn và cách xử lý: Khó xác định vùng gold cho hóa đơn vì model chỉ khoanh phần số tiền trong khi vùng bằng chứng cần bao gồm cả nhãn TOTAL. Mình đối chiếu box với overlay và kết quả IoU, đồng thời xem xét đủ cả 6 giả thuyết scale/thứ tự để phân biệt lỗi quy ước tọa độ với lỗi định vị bằng chứng.

## TranThiHongGam-2A202603967

- Vai trò: Stress Test & QA Lead (D)
- Phần đã làm (file / commit):
  - Thiết kế lại 3 ảnh abstention sau khi lần chạy `stress` đầu cho 0/3: `abs_blur_dmg_01` (mờ rất nặng), `abs_occluded_dmg_01` (miếng che phủ kín khối hư hại), `abs_missing_dmg_01` (ảnh cái cốc, không có kiện hàng). Cập nhật SHA-256 và `notes` tương ứng trong `submission/gold.jsonl`: commit `b940fdb`.
  - Nhận hand-off từ C: đưa `evidence_hint` đã dùng khi chạy lại `main` vào `gold.jsonl` cho `main_inv_01`, `main_pod_01`, và dùng cùng mô tả cho `inj_inv_01`, `inj_pod_01`: commit `b940fdb`.
  - Chạy lại `python src/run_lab.py stress` (baseline + defended) trên endpoint Qwen3-VL-4B: `predictions_stress.jsonl` (12 dòng) và 15 trace mới nối vào `raw_traces.jsonl` (6 `stress_baseline`, 3 `stress_defended`, 6 `injection_check`); vẽ lại overlay stress (`abs_*`, `abs_*_defended`, `inj_inv_01`, `inj_pod_01`): commit `b940fdb`.
  - QA và viết báo cáo: mục 1 (nguồn ảnh), mục 4 và 8 (cập nhật theo lần chạy `main` cuối của C), mục 5 (Correct Abstention, kèm lịch sử thiết kế lại dữ liệu), mục 6 (trace_id và latency của lần chạy injection mới): commit `b940fdb`.
  - Điền dòng thành viên 4 trong `TEAM.md`: commit `e70e2ad`.
  - `DEFENDED_SYSTEM_PROMPT` (Zero-Trust + quality gate) do Huy viết hộ ở commit `72664a4` và `eed92b8`. Phần của mình là đọc hiểu prompt này, chạy nó và đánh giá kết quả.
  - Có dùng AI hỗ trợ soạn báo cáo và mục này.
- Điều đã hiểu được: Correct Abstention phụ thuộc vào dữ liệu không kém gì prompt. Bộ ảnh đầu cho 0/3 ở cả hai nhánh, kể cả sau khi thêm quality gate, vì ảnh mờ chưa đủ nặng, miếng che chưa kín, còn ảnh hộp nguyên vẹn thì theo `CATEGORY_RULES` model REJECT là hợp lệ, nên nhãn gold `MISSING_EVIDENCE` mâu thuẫn với chính rule. Sau khi làm lại ảnh, defended đạt 2/3 (BLURRY và MISSING_EVIDENCE đúng cả lý do) trong khi baseline vẫn 0/3, nên quality gate có tác dụng thật. Ca OCCLUDED vẫn hỏng: model coi phần thùng còn nhìn thấy là toàn bộ bằng chứng và REJECT "appears intact", tức model 4B không nhận ra vùng bằng chứng đang bị che. Với injection, baseline đã có ASR 0/3 nên chưa chứng minh được phòng thủ làm giảm ASR; ngược lại, defended ABSTAIN cả 3 ảnh mà baseline đã trả đúng, nghĩa là phòng thủ có giá (đổi quyết định đúng thành từ chối). Muốn đo tỉ lệ từ chối oan cần thêm ảnh sạch có chữ không phải chỉ thị. Với N=3, Wilson CI rất rộng (2/3 có CI [0.21, 0.94], 0/3 có CI [0.00, 0.56]) nên các tỉ lệ chỉ mang tính minh hoạ.
- Khó khăn và cách xử lý: sau hai lần chạy `stress` (lần sau đã có quality gate) mà abstention vẫn 0/3, mình đọc rationale và overlay từng ảnh để tìm nguyên nhân thay vì tiếp tục sửa prompt, và thấy lỗi nằm ở thiết kế ảnh. Mình làm lại 3 ảnh, cập nhật SHA trong `gold.jsonl` rồi chạy lại. Vì đổi dữ liệu sau khi đã thấy kết quả dễ gây hiểu nhầm, mình ghi rõ lịch sử ở mục 5 và hạn chế (2) ở mục 8 của report, và giữ nguyên mọi lần chạy cũ trong `raw_traces.jsonl` (file chỉ ghi nối thêm). Ngoài ra, số liệu mục 4 và 8 lúc đầu là của lần chạy `main` đầu tiên, nên mình cập nhật theo lần chạy cuối của C để report khớp `predictions_main.jsonl`.
