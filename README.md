# FeCAM Study

Đồ án Nhập môn Học máy tái hiện **FeCAM** trên CIFAR-100. Nhóm xem xét hai câu hỏi: lưu thông tin về hình dạng từng lớp giúp tăng độ chính xác đến đâu, và bộ phân loại còn phân biệt được lớp mới tốt đến mức nào khi backbone đã đóng băng?

[Bài báo NeurIPS 2023](https://arxiv.org/pdf/2309.14062) · [Mã nguồn tác giả](https://github.com/dipamgoswami/FeCAM) · [Repository của nhóm](https://github.com/duongthienphu/fecam-study) · [Dự án W&B công khai][wb] · [Checkpoint backbone trên Kaggle](https://kaggle.com/datasets/759c055ebaf8110897f0f8f3f7e63a6ce3ac61771ab58d49aadc200a6c223ecf)

## Phương pháp và thiết lập

ResNet-18 học trên các lớp của task đầu, sau đó nhóm cố định backbone. Khi một lớp mới xuất hiện, FeCAM ước lượng tâm và covariance từ đặc trưng của lớp đó. Khi dự đoán, mô hình chọn lớp có khoảng cách Mahalanobis nhỏ nhất. Nhóm so sánh ba cách biểu diễn lớp: NCM chỉ lưu tâm, FeCAM dùng covariance chung và FeCAM dùng covariance riêng cho từng lớp. [Đặc tả phương pháp](docs/method.md)

Protocol chính bắt đầu với 50 lớp CIFAR-100, sau đó thêm 10 lớp mỗi task trong 5 task. Thứ tự lớp cố định với seed 1993. E1 dùng backbone seed 1. E3 giữ nguyên thứ tự lớp và thay đổi seed huấn luyện backbone qua 1, 2, 3. Sau mỗi task, mô hình phải chọn nhãn trong toàn bộ các lớp đã gặp. **Avg** là độ chính xác trung bình qua các task, **Final** là độ chính xác sau task cuối. [Protocol và định nghĩa metrics](docs/protocol.md)

## Thực nghiệm và nguồn kết quả

| Thực nghiệm | Câu hỏi hoặc đối chứng | Mã chạy và kết quả |
|---|---|---|
| E1 · Tái hiện Bảng 1 | Trên cùng checkpoint seed 1, NCM, covariance chung và covariance riêng khác nhau thế nào? | [Notebook](notebooks/kaggle_e1_table1.ipynb) · [Hướng dẫn](docs/experiment-e1-table1.md) · [Run FeCAM riêng][e1] |
| E2 · Ablation Bảng 4 | Giữ backbone cố định, thay bộ phân loại hoặc lần lượt bỏ các thành phần xử lý của FeCAM. | [Notebook](notebooks/kaggle_e2_table4.ipynb) · [Bảng so sánh 3 seed][e2] |
| E3 · Độ ổn định qua seed | Lặp lại ba bộ phân loại của E1 trên ba checkpoint. Kết quả seed 1 được dùng lại từ E1. | [Notebook](notebooks/kaggle_e3_seed_stability.ipynb) · [Hướng dẫn](docs/experiment-e3-seed-stability.md) · [Bảng tổng hợp][e3] |
| E4 · Nén covariance | Ở cùng số ma trận được phép giữ, tiêu chí chọn lớp nào cho độ chính xác tốt hơn? | [Notebook](notebooks/kaggle_e4_adaptive_covariance_compression.ipynb) · [Biểu đồ và bảng theo seed][e4] |
| E5 / E5b · Chuẩn hóa covariance | Khảo sát mức chuẩn hóa chung và riêng cho lớp ban đầu và lớp học thêm, cùng biến thể backbone B20. | [Thiết kế E5](docs/experiment-e5-split-covariance-norm.md) · [Thiết kế E5b](docs/experiment-e5b-base20.md) |
| P1 · Phụ thuộc vào backbone | Từ kết quả E5b, lấy cấu hình FeCAM chuẩn (α = 1) và so B20 với B50@70 trên cùng 70 lớp. | [Script tổng hợp từ E5b](scripts/upload_backbone_dependence_to_wandb.py) · [Kết quả theo task và seed][p1] |
| E06 · Một hay hai prototype? | So mức phù hợp của mô hình phân phối, kiểm tra đa đỉnh và đo ảnh hưởng lên độ chính xác phân loại. | [Notebook đa cụm](notebooks/e06-dau-hieu-da-cum.ipynb) · [Notebook đối chứng](notebooks/e06-so-sanh-1-va-2-prototype-cho-moi-lop.ipynb) · [Run đa cụm][e06] · [Run đối chứng][two] |

## Khảo sát bổ sung ngoài poster · E06: Một prototype có đủ để đại diện cho mỗi lớp?

FeCAM biểu diễn mỗi lớp bằng một tâm và một covariance. Nếu ảnh cùng nhãn tạo thành nhiều cụm tách biệt trong không gian đặc trưng, tâm lớp có thể rơi vào vùng thưa ảnh. E06 kiểm tra hai hệ quả riêng của giả thuyết này: đặc trưng có dấu hiệu đa đỉnh hay không, và việc dùng hai tâm có cải thiện phân loại hay không.

### Dấu hiệu đa đỉnh trên B50, seed 1

Với mỗi lớp, nhóm fit PCA 5 chiều trên 400 ảnh train, rồi so một Gaussian với hỗn hợp hai Gaussian dùng chung covariance qua log-likelihood trung bình trên 100 ảnh train giữ lại. **58/100 lớp** có log-likelihood cao hơn với hai thành phần ở cả ba lần chia. Ba lần chia dùng cùng một backbone. [Notebook](notebooks/e06-dau-hieu-da-cum.ipynb) · [Kết quả theo lớp][e06]

Để kiểm tra hình dạng phân phối trên dữ liệu độc lập, nhóm fit lại trên 500 ảnh train và chiếu 100 ảnh test của lớp lên hướng nối hai tâm. Một lớp được gắn cờ khi mô hình hai thành phần thắng cả ba lần chia, trọng số mỗi thành phần đạt ít nhất 10% ở các lần fit và kiểm định Hartigan dip đạt *q* ≤ 0,05 sau hiệu chỉnh Benjamini–Hochberg trên 100 lớp. Chỉ **lawn_mower** đạt đủ tiêu chí (*q* = 0,0388). Kết quả 58/100 đo khả năng mô tả dữ liệu giữ lại. Kết quả 1/100 đo bằng chứng đa đỉnh trên hướng chiếu đã chọn. [Run kiểm tra đa cụm][e06]

### Đối chứng một và hai prototype trên B50, ba seed

Ở từng seed, hai bộ phân loại dùng cùng checkpoint, tập test và covariance của mỗi lớp. Biến thể hai tâm dùng K-means trên đặc trưng train của từng lớp và lấy khoảng cách Mahalanobis nhỏ hơn trong hai khoảng cách đến tâm. Tại T5, cả hai đều chọn trong đủ 100 nhãn. Hai hàng Base và Incremental chia ảnh test theo **nhãn thật**. [Notebook](notebooks/e06-so-sanh-1-va-2-prototype-cho-moi-lop.ipynb) · [Bảng W&B tại T5][two]

| Nhóm ảnh test | Một tâm | Hai tâm | Δ trung bình | Δ seed 1 | Δ seed 2 | Δ seed 3 |
|---|---:|---:|---:|---:|---:|---:|
| Toàn bộ 100 lớp | 64,09% | 64,18% | +0,08 | +0,34 | −0,09 | 0,00 |
| 50 lớp base | 72,97% | 72,65% | −0,33 | −0,32 | −0,42 | −0,24 |
| 50 lớp incremental | 55,21% | 55,71% | +0,49 | +1,00 | +0,24 | +0,24 |

Hai cột accuracy là trung bình ba seed. Δ là chênh lệch hai tâm trừ một tâm, tính bằng điểm phần trăm trước khi làm tròn. Hai tâm giúp lớp incremental và làm giảm accuracy lớp base ở cả ba seed. Trên toàn bộ tập test, hiệu ứng trung bình chỉ **+0,08 điểm** và đổi dấu giữa seed 1 và seed 2. [Run so sánh prototype][two]

**Kết luận và hướng tiếp theo.** Nhóm ghi nhận một trường hợp có dấu hiệu đa đỉnh, nhưng chưa đủ bằng chứng kết luận một prototype là điểm yếu chung làm giảm accuracy trên CIFAR-100. Vì vậy E06 được lưu trong README như khảo sát bổ sung. Một phép thử tiếp theo là dùng validation để chọn lớp cần tâm thứ hai, sau đó đánh giá trên tập test độc lập và nhiều seed, đối chiếu với hai cấu hình đồng nhất ở trên.

## Chạy lại thực nghiệm

Từ thư mục gốc của repository, tạo môi trường Python và kích hoạt bằng `source .venv/bin/activate` trên Linux/macOS hoặc `.venv\Scripts\Activate.ps1` trên PowerShell. Cài PyTorch phù hợp với thiết bị theo [hướng dẫn data/backbone](docs/data-backbone.md), sau đó cài các phụ thuộc trong repo.

```bash
python -m venv .venv
# Kích hoạt môi trường và cài PyTorch trước khi chạy lệnh tiếp theo.
python -m pip install -r requirements.txt
```

**Kiểm tra nhanh trên CPU.** Hai lệnh sau chạy protocol rút gọn 5+5 lớp để kiểm tra pipeline và metrics. [Kết quả smoke-test](docs/data-backbone-validation.md)

```bash
python scripts/run_experiment.py --config configs/smoke.yaml --device cpu
python scripts/run_experiment.py --config configs/smoke_fecam.yaml --device cpu
```

**Tái hiện trên Kaggle.** Mở notebook tương ứng trong bảng thực nghiệm, gắn dataset checkpoint theo cấu hình đầu notebook và thiết lập `WANDB_API_KEY` trong Kaggle Secrets nếu cần ghi run. Notebook E1, E2 và E4 tự checkout nhánh thực nghiệm ghi trong ô cấu hình. Với E3, cần ba summary của E1 seed 1 và đường dẫn mẫu đến checkpoint theo seed. Lệnh đầy đủ, gồm `--seed1-summaries` và `--checkpoint-template`, có trong [hướng dẫn E3](docs/experiment-e3-seed-stability.md#run).

| Thư mục | Nội dung |
|---|---|
| [src/](src/) · [configs/](configs/) | Mã cài đặt dữ liệu, backbone, classifier, đánh giá và cấu hình chạy. |
| [scripts/](scripts/) · [notebooks/](notebooks/) | Entry point, tổng hợp kết quả, ghi W&B và notebook Kaggle/Colab. |
| [docs/](docs/) · [tests/](tests/) | Đặc tả phương pháp, protocol, hướng dẫn và kiểm thử. |
| [results/tables/](results/tables/) | Các CSV smoke-test được theo dõi bằng Git. Bảng tái hiện và số liệu poster được liên kết đến từng run ở trên. |

## Thành viên

| Thành viên | Phụ trách chính |
|---|---|
| Nguyễn Hoàng Ý Nhi · 24122008 | Thực nghiệm, metrics, W&B và phân tích chi phí bộ nhớ. |
| Trần Phước Minh Khang · 24122036 | Dữ liệu, backbone, cấu hình và đối chứng B20 với B50@70. |
| Dương Thiên Phú · 24122047 | FeCAM classifier, cơ sở toán học, ablation và khảo sát số prototype. |

Nhóm tự cài đặt phần cốt lõi từ bài báo và phụ lục. Khi sử dụng kết quả, dẫn bài báo cho phương pháp và dẫn run W&B tương ứng cho số liệu của nhóm.

[wb]: https://wandb.ai/duongthienphu-university-of-science-vnuhcm/fecam-study
[e1]: https://wandb.ai/duongthienphu-university-of-science-vnuhcm/fecam-study/runs/18qo7npy
[e2]: https://wandb.ai/duongthienphu-university-of-science-vnuhcm/fecam-study/runs/grh5hq8m
[e3]: https://wandb.ai/duongthienphu-university-of-science-vnuhcm/fecam-study/runs/b7wd8k8p
[e4]: https://wandb.ai/duongthienphu-university-of-science-vnuhcm/fecam-study/runs/smgvryme
[p1]: https://wandb.ai/duongthienphu-university-of-science-vnuhcm/fecam-study/runs/9ia705o2
[e06]: https://forge.coreweave.com/wandb/duongthienphu-university-of-science-vnuhcm/fecam-study/runs/1bogd1vx

[two]: https://forge.coreweave.com/wandb/duongthienphu-university-of-science-vnuhcm/fecam-study/runs/rphsjr96

