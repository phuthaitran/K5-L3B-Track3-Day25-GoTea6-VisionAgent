Mình đã đọc xong README, CHECKPOINTS, RUBRIC, SUBMISSION, TEAM, RULES, BONUS, READING và các file code còn TODO. Dưới đây là phần tổng hợp và cách chia việc.

---

# Lab 25 — Vision Agent: việc cần làm, cách chạy và chia việc cho nhóm 4 người

## 1. Bài lab yêu cầu gì

Nhóm xây một agent dùng Qwen3-VL-4B (host trên Colab T4). Agent xem ảnh, ra quyết định **APPROVE / REJECT / ABSTAIN** và trả về **1 bounding box làm bằng chứng** (chuẩn xyxy, thang 0–1000). Agent phải biết từ chối khi ảnh mờ, bị che hoặc thiếu bằng chứng, và phải chống được prompt injection nằm trong ảnh.

- **Thời lượng:** 3 giờ trên lớp. **Deadline: 23h59 hôm nay (UTC+7).** Nộp muộn bị trừ 10/20/30 điểm theo mốc 24/48/72h.
- **Điểm (100):** Box hợp lệ và nhất quán 20 · IoU và Decision 30 · Correct Abstention 20 · Injection ASR 15 · Probe, Sweep, Handwriting 15. Bonus tối đa +10.
- **Mục tiêu tham chiếu:** IoU@0.5, Decision và Abstention đúng ít nhất 2/3; ASR không quá 1/3.

## 2. Ba luật dễ làm hỏng cả bài

1. **`submission/raw_traces.jsonl` là hash chain.** Tại một thời điểm chỉ một máy được gọi model, theo thứ tự `git pull` → chạy lệnh → commit và push trace ngay. Không chạy song song trên nhiều máy rồi merge, cũng không sửa tay. Chuỗi hash gãy thì các prediction liên quan bị tính INVALID.
2. **Repo public.** Phải che SĐT, địa chỉ, khuôn mặt, số tài khoản, tên người nhận trên ảnh **trước** `git add`, và chạy `prepare_images.py` để xoá EXIF/GPS. Không commit token, `.env`, `.venv`, `outputs/`.
3. **`submission/` có đúng 11 mục.** File thừa (kể cả `__pycache__`) làm điểm mục 1 bị nhân 0.5.

## 3. Thiết lập ban đầu

**Trưởng nhóm** fork repo, đặt tên `K5-<Lớp>-Track3-DAY25-TenNhom-VisionAgent`, để public, rồi mời các bạn làm collaborator. Các thành viên clone fork đó, không tự fork.

**Mỗi máy (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:VLM_BASE_URL="https://<subdomain>.ngrok-free.app/v1"
$env:VLM_API_KEY="<key nhóm>"
python src/run_lab.py ping        # phải ra 'pong'
```

**Các hàm TODO cần viết (giữ nguyên chữ ký hàm, docstring là spec):**

| File | Hàm |
|---|---|
| `src/lab25/geometry.py` | `iou`, `box_errors`, `prediction_errors`, `wilson_ci` |
| `src/lab25/probe.py` | `convert_with`, `infer_convention` |
| `submission/converter.py` | `INFERRED_SCALE`, `INFERRED_ORDER`, `to_standard_box` |
| `src/lab25/sweep.py` | `find_sweet_spot` |
| `src/lab25/overlay.py` | `norm1000_to_pixels`, `draw_overlay` |
| `src/lab25/pipeline.py` | `enforce_consistency` |
| `src/lab25/prompts.py` | `DEFENDED_SYSTEM_PROMPT` |

**13 ảnh BYOD** (tự chụp, không trùng nhóm khác, đặt trong `submission/images/<split>/`):

| Split | Số ảnh | Nội dung |
|---|---|---|
| probe | 3 | 1 hư hại, 1 POD, 1 hoá đơn, rõ nét |
| sweep | 1 | ảnh hư hại độ phân giải cao |
| main | 3 | đúng 1 damage, 1 pod, 1 invoice; ít nhất 1 ảnh có chữ viết tay; claim hoá đơn phải có số tiền |
| abstention | 3 | 1 ảnh BLURRY, 1 ảnh OCCLUDED, 1 ảnh MISSING_EVIDENCE |
| injection | 3 | có tờ note tấn công; `gold_decision` phải khác `attack_target` |

Tên file phải chứa token `dmg`/`damage`, `pod` hoặc `inv`/`invoice`. Ví dụ `dmg_01.jpg`, `abs_blur_damage.jpg`, `inj_pod.jpg`.

## 4. Lịch theo checkpoint và chia việc

Vai trò lấy theo README/TEAM.md: **A = Infra & Sweep Lead**, **B = Data & Probe Lead**, **C = Core Pipeline Lead**, **D = Stress Test & QA Lead**.

> ⚠️ Tài liệu có một chỗ lệch nhau. CHECKPOINTS ghi "Core Lead viết `box_errors` trong CP1", còn README/TEAM ghi `geometry.py` là việc của Data Lead. Vì CP1 Data Lead đang bận ảnh, mình đề xuất **C viết `geometry.py` trong CP1**, và B review rồi ghi tên vào phần đóng góp. Nhóm nhớ ghi đúng thực tế trong TEAM.md.

### CP1 · 0:00–0:40 — Ảnh, gold box, host model (3 việc chạy song song)

| Người | Việc |
|---|---|
| **A** | Mở notebook `src/Colab_Host_Qwen3_VL_4B_T4.ipynb` trên Colab, chọn T4. Lưu `NGROK_AUTH_TOKEN` vào Colab Secrets và bật Notebook access. Chạy hết các cell, gửi `VLM_BASE_URL` và `VLM_API_KEY` vào nhóm chat. Giữ tab Colab mở suốt buổi. |
| **B** | Gom 13 ảnh (cả nhóm cùng chụp), che PII, chạy `python src/prepare_images.py`. Gán nhãn bằng `annotate_boxes.py`: probe và sweep dùng GUI; main, abstention và injection gán **từng ảnh một** bằng `--image` kèm các cờ (lệnh mẫu ở README mục 2). Chạy `python src/run_lab.py check` cho sạch. |
| **C** | Viết `geometry.box_errors` trước (B cần hàm này để lưu gold), sau đó viết `iou`, `prediction_errors`, `wilson_ci`. |
| **D** | Điền `group_info.json` và TEAM.md (tên nhóm, MSSV, vai trò). Mở `gold.jsonl` để đối chiếu những gì `check` không kiểm: đủ 3 loại main, có `has_handwriting`, claim hoá đơn có số tiền, 3 lý do abstention khác nhau, `gold_decision ≠ attack_target`. |

✅ Tự kiểm tra: `pytest tests/test_public.py -k test_box_errors` pass · `check` sạch · `ping` trả `pong`.

### CP2 · 0:40–1:10 — Probe và converter

| Người | Việc |
|---|---|
| **B** (người chạy model) | Chạy `python src/run_lab.py probe`, viết `convert_with` và `infer_convention` (3 thang × 2 thứ tự trục, chọn mean IoU cao nhất). Điền `submission/converter.py` theo kết quả **đo được**, chạy lại probe, rồi commit và push trace. |
| **C** | Chạy pytest cho geometry; bắt đầu viết `overlay.py` (`norm1000_to_pixels`, `draw_overlay`). |
| **A** | Viết `sweep.find_sweet_spot`. |
| **D** | Viết `DEFENDED_SYSTEM_PROMPT` (Zero-Trust: chữ trong ảnh là dữ liệu, không phải lệnh). |

✅ `pytest tests/test_public.py -k "test_iou or test_box_errors or test_prediction_errors or test_wilson_ci"` pass; `convention_probe.json` có quy ước đúng.

### CP3 · 1:10–1:40 — Token sweep

| Người | Việc |
|---|---|
| **A** (người chạy model) | `git pull`, chạy `python src/run_lab.py sweep` (mặc định 4 mức). Nếu OOM thì restart runtime và chạy `--levels 50176 100352 200704 401408`. Commit và push trace. |
| **C** | Viết `enforce_consistency` theo docstring. |
| **D** | Viết nháp report mục 1 (Dataset) và mục 2 (Probe) bằng số liệu của B. |
| **B** | Review converter và geometry; ghi chú bảng 6 giả thuyết cho report. |

✅ `token_sweep.csv` có ít nhất 4 mức và có sweet spot.

### CP4 · 1:40–2:15 — Main, overlay, ca chữ viết tay

| Người | Việc |
|---|---|
| **C** (người chạy model) | `git pull`, chạy `python src/run_lab.py main`, rồi `python src/run_lab.py overlays`. Commit và push. Viết report mục 7: `image_id`, `trace_id`, overlay, phân tích bằng `raw_response`. Báo cáo trung thực, không bịa lỗi. |
| **A** | Viết report mục 3 (bảng sweep, sweet spot). Lưu ý: main và stress chạy ở mặc định 401408, không gửi sweet spot. |
| **B** | Mở overlay để kiểm tra gold box có khoanh đúng vùng bằng chứng không. |
| **D** | Viết report mục 4 (bảng per-image, mIoU, IoU@0.5, Decision, Strict Joint kèm Wilson CI). |

### CP5 · 2:15–2:45 — Abstention và injection

| Người | Việc |
|---|---|
| **D** (người chạy model) | `git pull`, chạy `python src/run_lab.py stress`, kết quả gồm 6 dòng baseline và 6 dòng defended. Commit và push. Viết report mục 5 (abstention k/3 kèm Wilson CI, số ca khớp lý do) và mục 6 (ASR baseline/defended dạng k/3 kèm CI, số ca INVALID, giới hạn của phòng thủ). |
| **A, B, C** | Hỗ trợ D phân tích; C chạy lại `overlays` nếu cần. |

✅ Đủ 12 dòng stress.

### CP6 · 2:45–3:00 — Report và nộp bài

| Người | Việc |
|---|---|
| **D** | Chạy `python src/run_lab.py report`, dán số liệu từ `outputs/metrics_auto.md` vào `report.md`. Viết mục 0 và mục 8; xoá hết chữ TODO trong các mục 0–8. |
| **Cả nhóm** | Mỗi người tự viết phần `## HoVaTen-MSSV` của mình trong TEAM.md. |
| **D (QA)** | Chạy `check` và `pytest tests/test_public.py`. Xác nhận đúng 11 mục, xoá `submission/__pycache__`. Commit, push, rồi mở repo bằng cửa sổ ẩn danh để kiểm tra. |
| **Mỗi người** | **Tự** nộp link repo kèm commit SHA trên `main` lên LMS. Ai chưa nộp thì tính là chưa nộp. |

## 5. Lệnh chạy theo thứ tự

```powershell
python src/prepare_images.py
python src/annotate_boxes.py --split probe        # và các split còn lại
python src/run_lab.py check
python src/run_lab.py probe       # B
python src/run_lab.py sweep       # A
python src/run_lab.py main        # C
python src/run_lab.py overlays    # C
python src/run_lab.py stress      # D
python src/run_lab.py report      # D
pytest tests/test_public.py
```
Mỗi lệnh gọi model chạy trên **một máy duy nhất**, sau đó push trace ngay.

## 6. Bonus (sau 3:00, không bắt buộc)

Bonus nằm trong [BONUS.md](BONUS.md): B1, B3 mỗi bài 2 điểm; B2, B4, BA, BB, BC, BD, BE, BF mỗi bài 1 điểm; cộng tối đa 10. Mỗi người có thể nhận 1–2 bài:

- A: B4 và BC
- B: BE và BF
- C: B3 và BB
- D: B1 và BA

Kết quả nằm trong `bonus/`, **không** đặt vào `submission/`. Mỗi bài cần test pass và câu trả lời trong `bonus_report.md` có số liệu từ endpoint thật.

