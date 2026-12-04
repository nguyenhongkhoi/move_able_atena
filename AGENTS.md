# AGENTS.md — hướng dẫn cho AI agent (Codex, ...) làm việc trên repo này

**Trước khi làm bất cứ việc gì, đọc theo thứ tự:**
1. `CLAUDE.md` — rule dự án (máy code KHÔNG chạy train; chỉ viết code + `python -m py_compile`).
2. `BAN_GIAO_PHIEN.md` — mục **"★ DÀNH CHO AI TIẾP QUẢN"** ở đầu: luật cứng, run đang chạy trên máy nào, PID, cách theo dõi.
3. `HUONG_DAN_SSH.local.md` — địa chỉ SSH máy chạy (file chỉ có trên máy code, không có trong git).
4. `idea_structure_RL_model/DEVIATIONS.md` (mục Q1–Q4 cho bài MONET) và `idea_structure_RL_model/THAM_SO_MONET.md`.

**Tóm tắt luật cứng (chi tiết trong BAN_GIAO_PHIEN.md):**
- KHÔNG kill/dừng tiến trình trên máy chạy khi người dùng chưa bảo; nếu được bảo thì chỉ theo PID launcher đã ghi.
  Các máy chạy DÙNG CHUNG với người khác — không đụng tiến trình, venv, Anaconda, watchdog, tường lửa, Radmin, sshd.
- KHÔNG sửa code trên máy chạy. Sửa ở máy code, commit và push nhánh thử nghiệm đã chọn, rồi checkout nhánh đó trên máy chạy.
- KHÔNG xóa/ghi đè thư mục `results*` trên máy chạy (`evaluate.py` ghi đè run gốc nếu thiếu `--out`).
- Git: commit đứng tên người dùng, KHÔNG thêm dòng attribution AI. Repo PUBLIC: không commit IP, user, key, bản thảo bài.
- Trả lời người dùng bằng tiếng Việt, ngắn gọn; số liệu kèm nguồn ([CSV]/[LOG]); phân biệt số giữa run và số cuối.
- Thay đổi mô hình hoặc thiết kế theo phương án người dùng đã duyệt. Với thí nghiệm `monet_fd`, warden đứng yên và jam cả pilot lẫn mọi slot dữ liệu.
- Sàng lọc biến thể MONET với N=6. Chỉ chạy N=4 và N=8 sau khi người dùng chốt phương án.

## Danh mục thử nghiệm MONET

- Trước khi đề xuất, viết code hoặc chạy phép thử MONET, tra `idea_structure_RL_model/DANH_MUC_THU_NGHIEM_MONET.md`. Đối chiếu phương pháp, tập ứng viên, đặc trưng, cách chấm, horizon và cấu hình đánh giá.
- Nếu đã thử cùng thiết kế, dùng kết quả đã có. Khi chạy lại để xác nhận hoặc để tách một yếu tố, ghi cụ thể mục cũ, phần thay đổi và câu hỏi mới.
- Ghi mục mới trước lúc chạy. Khi có kết quả, cập nhật trạng thái, run_id, đường dẫn CSV/LOG, cấu hình đối chứng và kết luận vào cùng dòng.
