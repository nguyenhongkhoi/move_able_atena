# Danh mục thử nghiệm MONET

Tra bảng này trước khi đề xuất, viết code hoặc chạy thí nghiệm. Dùng khóa **chính sách gốc, tập ứng viên, đặc trưng, cách chấm, độ dài rollout, cấu hình và bộ seed đánh giá** để phát hiện phép thử đã có. Nếu chạy lại, ghi câu hỏi cần xác minh và phần khác biệt. Khi có kết quả, cập nhật trạng thái và nguồn ngay ở dòng tương ứng.

## Fourier với warden jam liên tục

Các số so sánh ở điều kiện nominal là **covert sum rate hiệu dụng trung bình mỗi slot** (bit/s/Hz), N=6, K=3, mốc 30 dBm, công suất jam 20 dBm, validation seed base 200000. `status.md` và CSV trong `results_monet_watchers/<run_id>/` là nguồn các kết quả dưới đây. Fourier gốc `cache_exact` đạt **11,2452**. Mốc PGA–WMMSE đầy đủ là **12,1003**.

| Run ID | Phương pháp đã thử | Kết quả nominal hoặc kết luận |
|---|---|---|
| `monet_fourier_motion_tuning_20261204120117` | Tập ứng viên với bước cố định và tập ứng viên học biên độ bước | `fixed_candidates` 10,0509 và `learned_steps` 9,9615. |
| `monet_fourier_fallback_20261204121325` | Quyết định fallback theo nhìn trước hoặc độ cong | `lookahead_gate` 11,0308 và `curvature_gate` 11,2529. |
| `monet_fourier_position_map_20261204131307` | Cache điểm đúng vị trí trong cùng block, khám phá theo bản đồ và quay lại vị trí đã thử | `cache_exact` 11,2452, `cache_explore` 11,2335, `cache_revisit` 10,9863. Chọn cache đúng vị trí để giảm thời gian. |
| `monet_fourier_rollout_candidates_20261204132853` | Đánh giá giữ chỗ, đổi bước, xoay hướng và phối hợp anten. Học bộ đề xuất theo rollout 3 slot | `rollout_proposer` 11,2084. Oracle trên các trạng thái cố định tăng 0,2405 qua 3 slot. |
| `monet_fourier_layout_tuning_20261204134736` | Đổi cỡ bước trên tập anten đang đi và hiệu chỉnh cặp anten | `scale_active` 11,2173 và `local_pair` 11,2480. |
| `monet_fourier_selector_tuning_20261204140543` | Học xếp hạng từng cặp, hiệu chuẩn ngưỡng trên tập riêng và chỉ can thiệp đầu block | `pairwise_rank` 11,1954, `calibrated_guard` 11,1372, `early_risk` 11,2179. |
| `monet_fourier_phase_features_20261204152924` | Thêm sin/cos của thay đổi pha trung bình theo công suất đường truyền, có và không có MLP hình học | `phase_fourier` 10,9283 và `phase_geometry_mlp` 10,8472. Mạng chấm và cấu hình chọn cũng khác Fourier gốc. |
| `monet_fourier_block_decisions_20261204161203` | Chọn giữ Fourier, dùng 60% bước hoặc thử ứng viên thứ hai ở đầu pilot block. Huấn luyện hai lượt | `block_ranker` 11,2639, chênh +0,0187 với CI 95% chứa 0. Oracle cùng trạng thái tăng 0,1863 theo block. |
| `monet_fourier_physics_features_20261204152948` | Đối chứng hai bộ xếp hạng cùng tập ứng viên, MLP, beamformer, mục tiêu 3 slot và số lượt chấm. Một bản có thêm độ lớn gradient, thay đổi tín hiệu/nhiễu user và rò rỉ | Đã xong [CSV/LOG]. Recall@4 nominal 85,31% → 95,48%, nhưng physics chỉ hơn context 0,0041 bit/s/Hz, CI 95% chứa 0. So với Fourier gốc, latency tăng từ 9,156 lên 13,762 ms/slot. Giữ Fourier gốc. So theo đối chứng trong cùng batch. |
| `monet_virtual_aod_sweep_20261204161028` | Sweep virtual AoD của warden kiểu Mao, `mu = 0, 0.10, 0.20, 0.30, 0.35`. Fourier gốc, physics seed 0 và PGA–WMMSE đầy đủ. Cùng sai số gốc theo seed và cùng cận Euclid `sqrt(2) * mu` cho ba bản. | Đã xong [CSV]. fourier 13.0755 → 0.0872, physics 13.1069 → 0.0851, pga_wmmse 14.1186 → 0.0731 từ mu=0 đến mu=0.35. Xem full/summary.csv và paired.csv. |
| `monet_virtual_aod_fine_sweep_20261204162411` | Lưới virtual AoD mới `mu = 0, 0.02, 0.04, 0.06, 0.08, 0.10` cho ba bản cũ. Chạy bốn điểm giữa và dùng lại 0, 0.10 từ sweep rộng cùng giao thức. | Đã xong [CSV]. fourier 13.0755 → 2.6498, physics 13.1069 → 2.6581, pga_wmmse 14.1186 → 2.4825 từ mu=0 đến mu=0.1. Xem full/summary.csv và paired.csv. |
| `monet_virtual_aod_review_grid_20261204174517` | Lưới chọn cấu hình mặc định `mu = 0, 0.05, 0.10, 0.15, 0.20`. Chạy 0.05 và 0.15 cho Fourier, physics, PGA–WMMSE. Dùng lại 0, 0.10 và 0.20 từ sweep rộng. | Đã xong [CSV]. fourier 13.0755 → 0.4645, physics 13.1069 → 0.4624, pga_wmmse 14.1186 → 0.4418 từ mu=0 đến mu=0.2. Xem full/summary.csv và paired.csv. |
| `monet_mlp_physics_ablation_20261204181656` | Thay Fourier bằng MLP ghép tham số trong bộ đề xuất mask và đầu vào bộ chọn physics. | Đã xong [CSV]. Cả năm CI 95% của MLP − Fourier chứa 0. Xem full/report/table.csv và paired.csv. |
| `monet_ppo_mlp_aod_table_20261204183958` | Đánh giá checkpoint PPO-MLP full-duplex N=6 seed 0 trên cùng 100 episode ở năm mốc virtual AoD, đo CPU batch 1. | Đã xong [CSV]. Kết quả lưu tham chiếu cho kiến trúc cũ. Bảng của Proposed Fourier + physics dùng MLP + physics làm ablation. |
| `monet_aod_baselines_20261204184949` | Mao MA-PDA, Hung-PPO, Hung-TD3 và FPA-WMMSE trên lưới virtual AoD chung, một seed, lưu mỗi episode và mỗi slot. | Đã xong seed 0 [CSV/LOG]. Đủ năm mốc AoD; Fourier + physics dẫn PGA–WMMSE tại bốn mốc có sai số, FPA-WMMSE 0% vi phạm, Mao MA-PDA và hai bản Hùng vi phạm nhiều. Xem `results_monet_watchers/monet_aod_baselines_20261204184949/report/by_seed.csv` và `status.md`. |
| `monet_aod_five_seeds_20261204204519` | Xác nhận bảng seed 0 với seed 1–4 cho bảy phương pháp. Huấn luyện lại đầu mask và bộ xếp hạng physics, giữ beamformer và ranker nền chung. Huấn luyện lại hai bản Hùng. Đổi bộ kênh ghép cặp cho cả bảy phương pháp ở từng seed. | Đủ 5 seed [CSV/LOG]. Fourier + physics đạt 0% vi phạm, dẫn PGA–WMMSE tại bốn mốc sai số và kém 1,0351 bit/s/Hz ở AoD bằng 0. Kết quả tại `monet/monet_aod_five_seeds_20261204204519/report/by_seed.csv` (main a739f27, results 02ad666), log tại `monet/monet_aod_five_seeds_20261204204519/status.md`. Bản bảo quản `archive/monet-fourier-physics-five-seed` tại `d1f4e7b`. |
| Actor chọn bước trực tiếp (`exp/monet-direct-motion-actor`) | Cùng tập 72 hành động sinh từ một gradient, encoder, beamformer, PPO/GAE và critic MLP. Đổi đầu mô phỏng VQC và đầu MLP ghép tham số. Actor chọn một bước khi suy luận. Khác bộ học xếp hạng rollout ở các dòng trên vì critic cập nhật actor bằng reward môi trường. | Đã code, chờ smoke và train seed 0. MONET FD, N=6, K=3, validation seed base 200000, năm mức AoD, paired CSV và CPU batch 1 so với Fourier + physics. |

## Các hướng MONET đã có trước chuỗi thử Fourier

Các nhánh dưới đây ghi nhận thiết kế đã thử hoặc đã triển khai. Tra tài liệu bàn giao và CSV của đúng run trước khi dùng các số để so với Fourier.

| Nhóm | Các hướng đã có | Nơi tra |
|---|---|---|
| Kiến trúc actor | Hybrid mã hóa biên độ, Fourier-MLP, PPO-MLP 256, MLP ghép số tham số, 6 qubit, ZZ toàn cặp hoặc vòng, bỏ khối USU4 | `exp/monet-actor-fd`, `exp/monet-qimarl-protocol` |
| Trọng số và vòng lặp bộ giải | Học trọng số AoD, Hybrid với PGA giảm số bước, đo lưới ngân sách của GS-Full | `exp/monet-learned-aod`, `exp/monet-hybrid-budget`, `exp/monet-gs-budget` |
| Beamformer học | Beam tự học, một nghiệm MMSE cộng residual, hiệu chỉnh rò rỉ, tăng độ rộng mạng | `exp/monet-beamforming-pilot`, `exp/monet-mmse-beamforming-pilot`, `exp/monet-beamforming-leakage-repair`, `exp/monet-beamformer-width` |
| Học di chuyển | Bước hướng dẫn gradient, PPO di chuyển, đổi credit assignment, nhãn PGA, chẩn đoán imitation, rollout mới, xếp hạng chung, tăng độ rộng ranker | `exp/monet-motion-guidance`, `exp/monet-ppo-motion-credit`, `exp/monet-pga-motion-imitation`, `exp/monet-motion-imitation-diagnostics`, `exp/monet-fresh-motion-rollout`, `exp/monet-motion-ranked-joint`, `exp/monet-ranker-width` |
| Sinh tập ứng viên | Mask proposer Fourier, VQC shortlist, Fourier search và các phép thử độ rộng/tìm kiếm | `exp/monet-mask-proposers`, `exp/monet-vqc-shortlist`, `exp/monet-fourier-search`, `exp/monet-motion-four-ablations` |
