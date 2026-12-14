# G-NSR — Tái lập & Mở rộng Zero-Shot Relation Extraction

## 1. Giới thiệu về Repository

Repository này được phát triển từ mã nguồn chính thức [`LyuKaiLun/G-NSR`](https://github.com/LyuKaiLun/G-NSR) của bài báo **"From Local Perspective to Global Reasoning: A Neuro-Symbolic Framework for Zero-Shot Relation Extraction"** (*Findings of ACL 2026*).

**Các điểm đã bổ sung & chỉnh sửa chính so với repo gốc:**
- **Ghi log có cấu trúc & hỗ trợ `--resume`:** Tự động ghi kết quả từng seed và tổng hợp ra `.jsonl`; `--resume` bỏ qua các seed đã hoàn thành trong `.jsonl`.
- **Tái lập đầy đủ Ablation Study**
- **Bổ sung thực nghiệm Cross-Domain:** Huấn luyện trên FewRel, lưu checkpoint đạt điểm tốt nhất của từng seed theo FewRel `test` F1 và đánh giá zero-shot sang **NYT & PubMed** ở cùng mức $m \in \{5, 10\}$.

### Cấu trúc Repository

```text
.
├── config.py                  # Định nghĩa & kiểm tra tham số dòng lệnh (in-domain, ablation, cross-domain)
├── main.py                    # Điểm vào chạy huấn luyện, đánh giá, --resume và luồng --cross_domain
├── modeling.py                # Kiến trúc mô hình G-NSR (encoder + neuro-symbolic reasoner)
├── training.py                # Vòng lặp train/eval và hàm giữ nguyên RNG khi eval tập đích
├── utils.py                   # DataLoader, collator và hàm tính Macro-P/R/F1
├── preprocess_cross_domain.py # Tải dữ liệu thô và tạo split/prompt cho NYT & PubMed
├── requirements.txt           # Danh sách thư viện Python cố định phiên bản
├── Datasets/                  # Dữ liệu & prompt cho wikizsl/, fewrel/, nyt/, pubmed/
├── checkpoints/               # Checkpoint tốt nhất từng seed khi chạy --cross_domain (không track bởi git)
└── logs/                      # Log chạy (.log), kết quả chi tiết (.jsonl) và bảng điểm (logs/scores/*.csv)
```

---

## 2. Phần cứng thực nghiệm

Toàn bộ kết quả tái lập và mở rộng trong repository này được thực nghiệm trên cấu hình máy:

| Thành phần | Thông số thực tế |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4090 (24 GB VRAM) — Driver `555.42.06` |
| **CPU** | Intel(R) Core(TM) i7-7700K @ 4.20GHz (8 threads) |
| **RAM** | 24 GB |

---

## 3. Kết quả thực nghiệm

Toàn bộ số liệu **In-Domain** và **Ablation** bên dưới là trung bình qua **5 seeds (`0..4`)** lấy theo `mean_best_epoch_metrics` (%) đúng theo giao thức đánh giá của G-NSR.

### 3.1. Kết quả In-Domain trên Wiki-ZSL & FewRel

*(Chênh lệch được tính so với kết quả công bố trong bài báo gốc).*

| Setting | Loại | Wiki-ZSL P. | Wiki-ZSL R. | Wiki-ZSL F1 | FewRel P. | FewRel R. | FewRel F1 | Avg. F1 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$m = 5$** | Tự chạy | 92.30 | 92.44 | **92.37** | 97.04 | 96.79 | **96.92** | **94.64** |
| **$m = 5$** | *Chênh lệch* | *-0.62* | *-0.72* | *-0.67* | *-0.49* | *-0.68* | *-0.58* | *-0.63* |
| **$m = 10$** | Tự chạy | 89.51 | 89.04 | **89.27** | 92.11 | 91.87 | **91.99** | **90.63** |
| **$m = 10$** | *Chênh lệch* | *-0.37* | *-0.84* | *-0.61* | *+0.52* | *+1.02* | *+0.77* | *+0.08* |
| **$m = 15$** | Tự chạy | 83.49 | 83.23 | **83.36** | 87.66 | 86.20 | **86.91** | **85.14** |
| **$m = 15$** | *Chênh lệch* | *+1.18* | *+2.11* | *+1.65* | *-0.92* | *-1.42* | *-1.19* | *+0.23* |
| **Trung bình F1** | Tự chạy | — | — | **88.33** | — | — | **91.94** | **90.14** |
| **Trung bình F1** | *Chênh lệch* | — | — | *+0.12* | — | — | *-0.33* | *-0.10* |

- **Trung bình chung cả 6 settings ($m \in \{5, 10, 15\}$ trên 2 datasets):** **90.14** (chênh lệch **-0.10** so với bài báo gốc).

### 3.2. Kết quả Ablation Study trên FewRel $m = 15$

| Phương pháp | Tự chạy P. | Tự chạy R. | Tự chạy F1 | Chênh lệch F1 |
| :--- | :---: | :---: | :---: | :---: |
| **G-NSR (Full)** | 87.66 | 86.20 | **86.91** | *-1.19* |
| `- w/o Duality` | 84.99 | 83.33 | **84.14** | *+0.47* |
| `- w/o Type Constraints` | 83.06 | 80.67 | **81.84** | *-2.12* |
| `- w/o Implication Loss` | 87.40 | 84.48 | **85.87** | *+0.66* |
| `- w/o Neuro-Symbolic Reasoner` | 85.67 | 83.18 | **84.37** | *+0.09* |
| `- w/o Local Perspective` | 84.30 | 83.33 | **83.81** | *+0.69* |

### 3.3. Kết quả Cross-Domain: FewRel → NYT & PubMed (Thực nghiệm bổ sung)

| Chuyển miền (Source → Target) | Setting | Precision (%) | Recall (%) | Macro-F1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| **FewRel → NYT** | $m = 5$ | 92.87 | 91.92 | **92.39** |
| **FewRel → NYT** | $m = 10$ | 87.15 | 86.12 | **86.63** |
| **FewRel → PubMed** | $m = 5$ | 68.55 | 65.88 | **67.01** |
| **FewRel → PubMed** | $m = 10$ | 54.67 | 52.16 | **53.38** |

---

## 4. Lưu trữ Logs & Kiểm chứng kết quả (Proof)

Toàn bộ log và file kết quả đối chứng cho các bảng thực nghiệm ở Mục 3 được lưu trực tiếp trong repository:
- `logs/`: Chứa toàn bộ log chạy (`.log`) và file kết quả chi tiết (`.jsonl`) cho cả 3 nhóm thực nghiệm (In-Domain, Ablation, Cross-Domain).
- `logs/scores/`: Chứa file `.csv` ghi nhận điểm từng epoch trên FewRel nguồn (`test`) và kết quả checkpoint được chọn trên NYT & PubMed ở thiết lập Cross-Domain.

Chạy lệnh sau ngay sau khi `git clone` để tự động tổng hợp và đối chiếu lại toàn bộ số liệu ở Mục 3 từ các file `.jsonl` trong `logs/`:

```bash
python3 -c "
import glob, json, os
res = {}
for p in sorted(glob.glob('logs/*.jsonl')):
    s = [json.loads(l) for l in open(p) if '\"m_summary\"' in l][-1]
    m = s.get('mean_source_selected_metrics') or s['mean_best_epoch_metrics']
    res[os.path.basename(p)] = m['f1'] * 100
    print(f'{os.path.basename(p):64s} P={m[\"precision\"]*100:5.2f}  R={m[\"recall\"]*100:5.2f}  F1={m[\"f1\"]*100:5.2f}')
w = sum(res[f'gnsr_wikizsl_m{m}.jsonl'] for m in (5,10,15)) / 3
f = sum(res[f'gnsr_fewrel_m{m}.jsonl'] for m in (5,10,15)) / 3
print(f'Avg F1 -> Wiki-ZSL: {w:.2f} | FewRel: {f:.2f} | Overall (6 settings): {(w+f)/2:.2f}')
"
```

---

## 5. Cài đặt môi trường & Dữ liệu

### 5.1. Tạo môi trường ảo và cài đặt thư viện

```bash
python3 -m venv .venvnsr
source .venvnsr/bin/activate

pip install --upgrade pip
# Thay cu121 bằng cu118 nếu máy dùng CUDA 11.8 (torch==2.3.0 hỗ trợ CUDA >= 11.8)
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Kiểm tra tương thích gói và GPU:

```bash
pip check
python -c "import torch, transformers; print('torch:', torch.__version__, '| transformers:', transformers.__version__, '| cuda:', torch.cuda.is_available())"
```

### 5.2. Dữ liệu & Base Model

Thư mục `Datasets/` đã chứa sẵn các split chuẩn và prompt cho cả In-Domain và Cross-Domain. Nếu muốn tải lại dữ liệu thô (`Datasets/raw/`) và tái tạo toàn bộ split Cross-Domain vào `./Datasets/`, chạy:

```bash
python preprocess_cross_domain.py
```

Base model `google-bert/bert-base-uncased` sẽ được thư viện `transformers` **tự động tải từ HuggingFace Hub ở lần chạy đầu tiên**. Nếu muốn tải sẵn model vào cache trước khi huấn luyện (ví dụ để kiểm tra kết nối mạng trước hoặc chạy offline với `HF_HUB_OFFLINE=1`), chạy lệnh sau:

```bash
python -c "
from transformers import AutoTokenizer, AutoModel
AutoTokenizer.from_pretrained('google-bert/bert-base-uncased')
AutoModel.from_pretrained('google-bert/bert-base-uncased')
"
```

---

## 6. Hướng dẫn chạy tái lập

### 6.1. Huấn luyện & đánh giá In-Domain (Wiki-ZSL / FewRel)

Ví dụ chạy trên `FewRel` ở mức `m = 15` (mặc định chạy 5 seeds `0..4`, 3 epochs/seed):

```bash
python main.py \
  --encoder_name="google-bert/bert-base-uncased" \
  --dataset="fewrel" \
  --num_unseen_labels="unseen_15"
```

Chạy đầy đủ cả 2 bộ dữ liệu `wikizsl` và `fewrel` cho $m \in \{5, 10, 15\}$ (có thể thêm `--resume` nếu muốn chạy tiếp từ các seed đã hoàn thành trong file `.jsonl`):

```bash
for ds in wikizsl fewrel; do
  for m in 5 10 15; do
    python main.py \
      --encoder_name="google-bert/bert-base-uncased" \
      --dataset="$ds" \
      --num_unseen_labels="unseen_${m}" \
      --error_output="logs/gnsr_${ds}_m${m}.jsonl" \
      --resume
  done
done
```

### 6.2. Chạy Ablation Study trên FewRel $m = 15$

```bash
for abl in wo_duality wo_type_constraints wo_implication_loss wo_reasoner wo_local; do
  python main.py \
    --encoder_name="google-bert/bert-base-uncased" \
    --dataset="fewrel" \
    --num_unseen_labels="unseen_15" \
    --ablation="$abl" \
    --error_output="logs/gnsr_fewrel_m15_${abl}.jsonl" \
    --resume
done
```

### 6.3. Chạy thực nghiệm Cross-Domain (FewRel → PubMed & NYT)

```bash
for m in 5 10; do
  python main.py \
    --encoder_name="google-bert/bert-base-uncased" \
    --dataset="fewrel" \
    --num_unseen_labels="unseen_${m}" \
    --cross_domain \
    --resume
done
```

---

## 7. Trích dẫn (Citation)

Nếu bạn sử dụng repository này cho nghiên cứu hoặc học tập, vui lòng trích dẫn bài báo gốc **G-NSR**:

```bibtex
@inproceedings{lyu-etal-2026-local,
    title = "From Local Perspective to Global Reasoning: A Neuro-Symbolic Framework for Zero-Shot Relation Extraction",
    author = "Lyu, Kailun and
      Zhang, Fu and
      Li, Zehan and
      Cheng, Jingwei",
    editor = "Liakata, Maria and
      Moreira, Viviane P. and
      Zhang, Jiajun and
      Jurgens, David",
    booktitle = "Findings of the Association for Computational Linguistics: ACL 2026",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-acl.1492/",
    doi = "10.18653/v1/2026.findings-acl.1492",
    pages = "29844--29856",
}
```
