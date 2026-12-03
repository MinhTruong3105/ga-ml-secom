ỨNG DỤNG THUẬT TOÁN DI TRUYỀN ĐỂ TÌM THAM SỐ CHO MÔ HÌNH HỌC MÁY

Mã nguồn, cấu hình, dữ liệu SECOM đã xử lý và kết quả thực nghiệm chính
nằm trong thư mục Source. Thư viện Python được khai báo trong
Source/requirements.txt. Môi trường thực nghiệm sử dụng Python 3.14.4.

Cài đặt trên Windows PowerShell

Từ thư mục gốc của kho, chạy:

    cd source_code/Source
    py -3.14 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Kiểm tra và chạy thử

    .\.venv\Scripts\python.exe -m unittest discover -s tests -v
    .\.venv\Scripts\python.exe -m src.run_experiment_v3 --config configs/stage1_clean_smoke_v3.json

Tái lập thực nghiệm

Chạy các lệnh sau theo thứ tự, từ thư mục Source. Để giữ nguyên kết quả
đã nộp, hãy chạy trong bản sao cục bộ riêng. Giai đoạn 4 có thể mất
nhiều thời gian vì chạy kiểm định chéo lồng.

    .\.venv\Scripts\python.exe -m src.run_v3_mechanics --config configs/stage2_mechanics_screening_v3.json
    .\.venv\Scripts\python.exe -m src.run_v3_budget_confirmation --config configs/stage3_budget_confirmation_v3.json
    .\.venv\Scripts\python.exe -m src.run_v3_final_confirmation --config configs/stage4_final_confirmation_v3.json
    .\.venv\Scripts\python.exe -m src.run_v3_stage5_analysis --config configs/stage5_analysis_v3.json

Xem kết quả mà không cần huấn luyện lại

    Source/results/v3/stage4-final-confirmation-20261119/comparison_summary.csv
    Source/results/v3/stage4-final-confirmation-20261119/paired_comparisons.csv
    Source/results/v3/stage5-analysis-20261119/figures/

Chi tiết cấu hình, kết quả và kiểm tra tính toàn vẹn có trong
Source/README.md, Source/SOURCE_INVENTORY.txt và Source/MANIFEST_SHA256.csv.
