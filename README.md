# So sánh SOA và MISOA cho bài toán tối ưu đường đi

Đồ án so sánh hai thuật toán tối ưu trên bài toán người du lịch và các hàm chuẩn. [Ứng dụng Streamlit](app.py) cho phép quan sát lộ trình và so sánh kết quả của hai thuật toán. [main.py](main.py) chứa phần cài đặt SOA và MISOA.

## Chạy ứng dụng

Từ thư mục gốc trong môi trường Python có NumPy, pandas, Matplotlib và Streamlit:

```sh
python -m pip install numpy pandas matplotlib streamlit openpyxl
python -m streamlit run app.py
```

## Đối chiếu thực nghiệm

[Chương trình benchmark](benchmarks/tester.py) so sánh hai thuật toán trên bốn hàm F1, F2, F9 và F10. Mỗi cấu hình dùng 30 tác tử, tối đa 500 vòng lặp và 30 lần chạy độc lập. Bảng thống kê gồm giá trị tốt nhất, kém nhất, trung bình và độ lệch chuẩn.

Xem [bảng kết quả đã lưu](results/excel_reports/Benchmark_Results.xlsx). Lệnh `python benchmarks/tester.py` chạy lại thí nghiệm và ghi kết quả vào tệp Excel đó.
