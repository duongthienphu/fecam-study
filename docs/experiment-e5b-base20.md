# E5b — Backbone chỉ học 20 lớp base

## Câu hỏi

Nếu backbone chỉ được huấn luyện trên 20 lớp base thay vì 50, accuracy của FeCAM
giảm bao nhiêu? Lớp incremental có chịu ảnh hưởng nhiều hơn lớp base không?

## Thiết kế

- **B20**: base = 20 lớp đầu của class order 1993 (một phần base của E5). 30 lớp base
  còn lại của E5 bị bỏ. Các task 1–5 giữ đúng E5, nên có 70 lớp và 6 mốc T0–T5
  (`TaskSplit(initial_classes=20, skip_classes=30)`,
  `configs/experiments/e5b_base20.yaml`).
- Recipe huấn luyện backbone giống hệt B50: 200 epoch, SGD lr 0,1, cosine,
  weight decay 1e-4, batch 128. Dùng seed 1, 2, 3.
- Classifier giống E5: FeCAM classwise, Tukey 0,5, shrinkage γ1 = γ2 = 1, L2 như E1.
  α chung ∈ {0; 0,5; 1}.

Ba cấu hình được đánh giá trên cùng ảnh test, so sánh theo **id lớp gốc** của CIFAR-100:

| Tên | Backbone | Lớp được đánh giá |
|---|---|---|
| B50 | E5 | 100 lớp (như E5) |
| B50@70 | E5 | 70 lớp của B20 — đối chứng công bằng |
| B20 | mới | 70 lớp |

**Phép so sánh chính là B20 − B50@70**, vì hai cấu hình chỉ khác nhau ở backbone. B20
so với B50 không công bằng: B20 có ít hơn 30 lớp cạnh tranh, nên dù feature giống hệt
thì accuracy vẫn cao hơn. Ví dụ khi dùng trọng số B50 cho cả hai, lớp incremental đã
cao hơn khoảng 5 điểm.

`within_inc` / `within_shared_base` là accuracy khi argmin chỉ xét các lớp cùng nhóm.
Hai chỉ số này đo chất lượng feature mà không bị ảnh hưởng bởi việc nhầm giữa hai nhóm.

## Chạy

Trên Kaggle: `notebooks/kaggle_e5b_base20.ipynb`. Cần bật GPU và Internet, và gắn
Dataset backbone B50. Notebook huấn luyện backbone B20 (mỗi seed khoảng 1–1,5 giờ), rồi
đánh giá và vẽ hình.

Cục bộ:

```powershell
python scripts/run_experiment.py train-base --config <config có seed S> --output outputs/e5b/backbone-b20-seedS --device cuda:0
python scripts/run_e5b.py --b20-checkpoints <3 base.pt B20> --b50-checkpoints <3 base.pt B50> --output-dir outputs/e5b-base20
python scripts/report_e5b.py outputs/e5b-base20/results.json
```

## Đầu ra (`report/`)

| File | Nội dung |
|---|---|
| `e5b_table_seed{S}.csv`, `e5b_table_mean.csv` | Mọi chỉ số tại T0–T5 cho B50, B50@70, B20 và B20 − B50@70, theo α. Bảng mean có thêm cột SD |
| `e5b_long.csv` | Dạng dài: backbone × seed × α × task |
| `e5b_per_class.csv` | Accuracy từng lớp ở task cuối (α = 1) |
| `e5b_figure_seed{S}.png`, `e5b_figure.png` | α = 1: cột accuracy tại từng mốc của B50 / B50@70 / B20, gồm tất cả lớp, 20 lớp base chung và 50 lớp incremental |
| `e5b_figure_alpha_seed{S}.png`, `e5b_figure_alpha.png` | B50@70 (đường liền) và B20 (đường đứt) với α 0; 0,5; 1 |

## Liên quan

`scripts/diagnose_e5_bias.py` là bước chẩn đoán của E5 (B50): đo nhầm lẫn giữa nhóm
base và incremental, và accuracy khi chỉ chọn trong nhóm, theo α.
