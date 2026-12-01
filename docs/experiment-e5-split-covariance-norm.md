# E5 — Chuẩn hóa covariance riêng cho lớp base và incremental

## Câu hỏi

FeCAM chuẩn hóa mọi covariance lớp về ma trận tương quan (Eq. 7). Lớp **base**
(50 lớp task 0) là lớp dùng để huấn luyện backbone, nên feature của chúng gọn và
có thang khác lớp **incremental** (50 lớp task 1–5, thêm sau khi đóng băng
backbone). E5 hỏi: dùng mức chuẩn hóa riêng cho hai nhóm có tốt hơn một mức
chung không?

## Thiết kế

Mức chuẩn hóa α áp lên covariance sau shrinkage S (Eq. 8):

R_α = D^(−α/2) · S · D^(−α/2), D = diag(S)

α = 0 giữ nguyên S; α = 1 đúng Eq. (7). Thử α ∈ {0; 0,5; 1} cho lớp base và lớp
incremental → 9 cặp (α_base, α_inc).

Giữ cố định trong mọi cấu hình: cùng checkpoint trong mỗi seed, class order
1993, FeCAM classwise, Tukey β = 0,5, shrinkage γ1 = γ2 = 1, L2 như E1 (chuẩn hóa
query trước và sau Tukey, chuẩn hóa prototype).

**Đánh giá.** Với mỗi backbone seed 1, 2, 3: fit trên toàn bộ ảnh train, đo trên
tập test CIFAR-100 ở mọi task T0–T5 (50 → 100 lớp đã thấy) cho cả 9 cặp. Không
tách tập validation.

**Mốc so sánh.** α = (1, 1) là cấu hình E1 classwise. E1 chỉ có seed 1; với seed
2 và 3 đó là cấu hình E3 classwise (config E1, đổi training seed). Nếu truyền
`--e1-summaries`, cấu hình α = (1, 1) phải tái tạo accuracy từng session của
summary chạy trên cùng checkpoint (sai số ≤ 0,1 điểm %). Nếu lệch, run vẫn hoàn
tất nhưng in cảnh báo và ghi `passed: false` trong `results.json`; cần tìm
nguyên nhân trước khi so số E5 với bảng E1/E3 cũ.

**Bảng chính và bảng phụ**, đều tính Δ so với α = (1, 1):
- chính — α chung: (0, 0) và (0,5; 0,5);
- phụ — chỉ đổi lớp incremental: (1, 0) và (1; 0,5). Ở T0 chỉ có lớp base nên hai cấu
  hình này trùng E1 theo cách xây dựng; khác biệt chỉ có thể xuất hiện từ T1.

Bốn cặp còn lại vẫn nằm trong `e5_test_long.csv`.

## Hạn chế cần nêu khi báo cáo

- **So sánh trực tiếp trên test.** Không có tập validation riêng, nên nếu chọn α
  tốt nhất từ bảng này thì con số đó lạc quan. Bảng nên được đọc như phân tích độ
  nhạy theo α.
- **Thang khoảng cách.** Với α < 1, khoảng cách Mahalanobis giữ thang phương sai
  feature; khi α_base ≠ α_inc, hai nhóm có thang khoảng cách khác nhau, argmin có
  thể gần như chỉ chọn một nhóm. Lợi/thiệt quan sát được gồm cả hiệu ứng thang
  này, không chỉ "chất lượng covariance". Cần xem cột Acc_base/Acc_incremental.
- Ba seed chỉ đổi training seed của backbone; class order không đổi.

## Chạy

Trên Kaggle: mở `notebooks/kaggle_e5_split_covariance_norm.ipynb`, bật GPU và
Internet, gắn Dataset backbone 3 seed (`backbone-seed1..3/base.pt`), tùy chọn gắn
kết quả E1/E3, thêm Secret `WANDB_API_KEY`, rồi Run All.

Cục bộ:

```powershell
python scripts/run_e5.py --checkpoints path/to/backbone-seed1/base.pt path/to/backbone-seed2/base.pt path/to/backbone-seed3/base.pt `
  --e1-summaries outputs/e1/seed1/fecam_classwise/summary.json `
  --output-dir outputs/e5 --device cuda:0
python scripts/report_e5.py outputs/e5/results.json
python scripts/upload_e5_to_wandb.py outputs/e5/results.json
```

## Đầu ra

| File | Nội dung |
|---|---|
| `outputs/e5/results.json` | 9 cặp × 3 seed, mọi task |
| `report/e5_table_seed1.csv`, `seed2`, `seed3` | **Bảng chính** (α chung), mỗi seed một bảng: T0–T5 và Avg của accuracy trên lớp đã thấy, kèm Δ so với E1 |
| `report/e5_table_mean.csv` | Bảng chính trung bình 3 seed |
| `report/e5_supp_inc_only_*.csv` | Bảng phụ (1, α), theo từng seed và trung bình |
| `report/e5_test_long.csv` | Đủ 9 cặp: `acc_base`, `acc_incremental`, `acc_seen` theo seed và task |
| `report/e5_test_per_class.csv` | Accuracy từng lớp ở task cuối và Δ so với E1 |
| `report/e5_figure_seed{S}.png`, `e5_figure.png` | Accuracy test trên tất cả lớp đã thấy tại T0–T5, α chung 0; 0,5; 1 (E1); từng seed và trung bình |
| `report/e5_figure_groups_seed{S}.png`, `e5_figure_groups.png` | Tương tự, tách lớp base và lớp incremental |
| `report/e5_figure_pairs_seed{S}.png`, `e5_figure_pairs.png` | Đủ 9 cặp dạng lưới 3×3: Avg, Final, Acc_base, Acc_incremental |

## W&B

Theo khuôn Table 4 của E2, gồm 3 run trong group `E5`
(`scripts/upload_e5_to_wandb.py`; `--parts` để chỉ upload một phần):

| Phần | Run | Nội dung |
|---|---|---|
| `table` | `E5-1-alpha-pairs-results` | `alpha_pairs`: 9 cặp × 3 seed, cột trùng tên với E2, thêm `alpha_base`, `alpha_inc`, `acc_base_pct`, `acc_incremental_pct` và Δ so với α = (1, 1); `alpha_pairs_mean`: mean và sample SD |
| `tasks` | `E5-2-accuracy-by-task` | Accuracy theo mốc của đủ 9 cặp (lớp đã thấy, base, incremental) và 3 biểu đồ đường 9 cặp (trung bình seed) |
| `figures` | `E5-3-figures` | Cột accuracy theo mốc (α chung), theo nhóm lớp, và lưới 3×3 của 9 cặp; từng seed và trung bình |

Số tham chiếu paper chỉ có cho (0, 0) và (1, 1). E2 tính điểm bằng
pseudo-inverse, E5 chuẩn hóa L2 như E1, nên không so trực tiếp số E5 với số E2.
