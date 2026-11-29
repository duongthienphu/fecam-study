# E5 — Chuẩn hóa covariance riêng cho lớp base và incremental

## Câu hỏi

FeCAM chuẩn hóa mọi covariance lớp về ma trận tương quan (Eq. 7). Lớp **base**
(50 lớp task 0) là lớp dùng để huấn luyện backbone, nên feature của chúng gọn và
có thang khác lớp **incremental** (50 lớp task 1–5, thêm sau khi đóng băng
backbone). E5 hỏi: dùng mức chuẩn hóa riêng cho hai nhóm có tốt hơn một mức
chung không?

## Thiết kế

Mức chuẩn hóa β áp lên covariance sau shrinkage S (Eq. 8):

R_β = D^(−β/2) · S · D^(−β/2), D = diag(S)

β = 0 giữ nguyên S; β = 1 đúng Eq. (7). Thử β ∈ {0; 0,5; 1} cho lớp base và lớp
incremental → 9 cặp (β_base, β_inc). Ba cặp bằng nhau là đối chứng dùng chung.

Giữ cố định trong mọi cấu hình: checkpoint backbone **seed 1** (class order 1993),
FeCAM classwise, Tukey β = 0,5, shrinkage γ1 = γ2 = 1, L2 như E1 (chuẩn hóa query
trước và sau Tukey, chuẩn hóa prototype).

**Validation.** Giữ lại 10% ảnh train mỗi lớp (50 ảnh/lớp, chia stratified theo
chỉ số hàng CIFAR gốc). Prototype/covariance fit trên 90% còn lại. Lặp với 3 seed
chia validation (1, 2, 3); đây là "seed" trong bảng test.

**Chọn cấu hình** (cho từng seed chia, chỉ dựa trên validation):
- mức chung tốt nhất: trong 3 cặp bằng nhau;
- cặp riêng tốt nhất: trong cả 9 cặp;
- tiêu chí: Final Acc (100 lớp) trên validation; hòa → Avg Acc → ưu tiên mức
  chung → β gần 1 (gần paper).

`selection.json` được ghi trước khi đánh giá test; test chỉ chạy cho các cấu
hình đã chọn, fit lại trên 100% ảnh train.

**Kiểm tra hồi quy.** Nếu truyền `--e1-summaries`, cấu hình β = (1, 1) fit trên
100% train phải tái tạo accuracy từng session của E1 classwise seed 1 (sai số
≤ 0,1 điểm %), xác nhận pipeline dùng feature cache giống `run_experiment.py`.

## Hạn chế cần nêu khi báo cáo

- **Validation lớp base lạc quan.** Backbone đã thấy toàn bộ ảnh train lớp base,
  kể cả 10% giữ lại, nên accuracy validation của lớp base cao hơn thực tế; β_base
  được chọn có thể lệch. Lớp incremental không bị ảnh hưởng.
- **Thang khoảng cách.** Với β < 1, khoảng cách Mahalanobis giữ thang phương sai
  feature; khi β_base ≠ β_inc, hai nhóm có thang khoảng cách khác nhau và argmin
  nghiêng về một nhóm. Lợi/thiệt quan sát được gồm cả hiệu ứng thang này, không
  chỉ "chất lượng covariance". Cột Acc_base/Acc_incremental cho thấy sự dịch chuyển đó.
- Một checkpoint: test cho một cặp β là tất định; các dòng test giữa các seed chia
  chỉ khác nhau khi lựa chọn khác nhau. Dòng giống nhau nghĩa là lựa chọn ổn định.

## Chạy

Trên Kaggle: mở `notebooks/kaggle_e5_split_covariance_norm.ipynb`, bật GPU và
Internet, gắn Dataset backbone 3 seed (chứa `backbone-seed1/base.pt`), tùy chọn
gắn kết quả E1 seed 1, thêm Secret `WANDB_API_KEY`, rồi Run All.

Cục bộ:

```powershell
python scripts/run_e5.py --checkpoints path/to/backbone-seed1/base.pt `
  --e1-summaries outputs/e1/seed1/fecam_classwise/summary.json `
  --output-dir outputs/e5 --device cuda:0
python scripts/report_e5.py outputs/e5/results.json
python scripts/upload_e5_to_wandb.py outputs/e5/results.json
```

## Đầu ra

| File | Nội dung |
|---|---|
| `outputs/e5/selection.json` | Lựa chọn trên validation, ghi trước khi chạm test |
| `outputs/e5/results.json` | Toàn bộ kết quả validation (27 lần chạy) và test |
| `report/e5_validation.csv` | 9 cặp × 3 seed chia + dòng `mean`; `shared_control` đánh dấu 3 cặp đối chứng; `selected_as` đánh dấu lựa chọn |
| `report/e5_test.csv` | Mức chung tốt nhất vs cặp riêng tốt nhất theo seed chia và theo task: `acc_base`, `acc_incremental`, `acc_seen` (= Final Acc ở task 5) |
| `report/e5_test_per_class.csv` | Accuracy từng lớp ở task cuối cho hai cấu hình và Δ |
| `report/e5_figure.png` | (a) heatmap Final Acc validation của 9 cặp; (b) Δ accuracy test (cặp riêng − mức chung) theo nhóm lớp (base, task 1…5) |

## W&B

`upload_e5_to_wandb.py` đưa lên project `fecam-study` (entity
`duongthienphu-university-of-science-vnuhcm`), group `e5-split-covariance-norm`:
một run cho mỗi cấu hình test đã chọn (log accuracy theo task) và một run
`e5-summary` chứa 3 bảng, hình và artifact kết quả.
