# monet_fourier_physics_features_20261204152948

**đã xong** [LOG], Busan, launcher PID 37840. Xác nhận `ALL_DONE EXIT=0` trong `logs/status.log`.

2026-12-04T17:31:50.9169477+09:00 LAUNCH_PID=37840 CPU_AFFINITY=16 GPU NVIDIA GeForce RTX 4090, 0, 64, 24075
2026-12-04T17:31:50.9209558+09:00 START smoke PID=37840
2026-12-04T17:32:05.3686247+09:00 DONE smoke EXIT=0
2026-12-04T17:32:05.3696253+09:00 START full PID=37840
2026-12-04T17:48:25.0025609+09:00 DONE full EXIT=0

2026-12-04T17:49:27.3151112+09:00 DONE timing EXIT=0

2026-12-04T17:49:27.3161103+09:00 ALL_DONE EXIT=0

## Kết quả

- [CSV](full/audit.csv) Recall@4 của context và physics lần lượt là 85,31% và 95,48% nominal, 81,17% và 85,06% khi bất định AoD lớn.
- [CSV](full/summary.csv) Nominal: Fourier gốc 11,6294, context 11,6461, physics 11,6502 bit/s/Hz. Khi bất định AoD lớn: 7,7886, 7,7900 và 7,7919 bit/s/Hz. Cả ba bản đều 0% vi phạm.
- [CSV](full/paired.csv) Physics hơn context 0,0041 ở nominal và 0,0019 ở AoD lớn. Cả hai CI 95% chứa 0.
- [CSV](timing/latency.csv) Batch 1: Fourier 9,156, context 11,903 và physics 13,762 ms/slot. Giữ Fourier gốc.



    + CategoryInfo          : NotSpecified: (Cloning into 'repo'...:String) [], RemoteException     + FullyQualifiedErrorId : NativeCommandError
