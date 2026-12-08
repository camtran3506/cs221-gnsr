# G-NSR — Tái lập & Mở rộng Zero-Shot Relation Extraction

## 1. Giới thiệu về Repository

Repository này được phát triển, tái lập và mở rộng từ mã nguồn chính thức [`LyuKaiLun/G-NSR`](https://github.com/LyuKaiLun/G-NSR) của bài báo **"From Local Perspective to Global Reasoning: A Neuro-Symbolic Framework for Zero-Shot Relation Extraction"** (*Findings of ACL 2026*), sử dụng backbone `google-bert/bert-base-uncased` cho bài toán **Zero-Shot Relation Extraction (ZSRE)**.

**Các điểm đã bổ sung & chỉnh sửa chính so với repo gốc:**
- **Ghi log có cấu trúc & hỗ trợ tiếp tục chạy (`main.py`, `config.py`):** Tự động xuất kết quả từng seed, danh sách mẫu lỗi cứng và bản tổng hợp toàn cục ra file `.jsonl` (`seed_summary`, `seed_error_sample`, `m_summary`), hỗ trợ `--error_output` và `--resume`.
- **Tái lập đầy đủ Ablation Study (`config.py`, `modeling.py`, `training.py`, `utils.py`):** Bổ sung tham số `--ablation` với các cấu hình `none`, `wo_duality`, `wo_type_constraints`, `wo_both`, `wo_implication_loss`, `wo_reasoner`, `wo_local` để đối chiếu **Table 4** trên FewRel ($m = 15$).
- **Chọn checkpoint theo `dev` & mở rộng Cross-Domain (`--select_by_dev`, `--cross_domain`, `preprocess_cross_domain.py`):** Bổ sung chế độ chọn checkpoint tốt nhất trên tập `dev` và thiết lập thực nghiệm chuyển miền **FewRel (75 quan hệ train / 5 quan hệ dev) → NYT & PubMed** ($m \in \{5, 10\}$), tự động lưu bảng điểm chi tiết vào `logs/scores/`.

---

## 2. Phần cứng & Môi trường thực nghiệm

Toàn bộ kết quả tái lập và mở rộng trong repository này được thực nghiệm trên cấu hình máy:

| Thành phần | Thông số thực tế |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4090 (24 GB VRAM) — Driver `555.42.06` |
| **CPU** | Intel(R) Core(TM) i7-7700K @ 4.20GHz (8 threads) |
| **RAM** | 24 GB |
| **Môi trường phần mềm** | Python `3.12.2`, PyTorch `2.3.0+cu121` *(các thư viện khác xem `requirements.txt`)* |

*(Lưu ý: Bài báo gốc cũng thực nghiệm trên GPU NVIDIA RTX 4090 24 GB VRAM).*

---

## 3. Kết quả thực nghiệm so với bài báo gốc

Toàn bộ số liệu **In-Domain** và **Ablation** bên dưới là trung bình qua **5 seeds (`0..4`)** lấy theo `mean_best_epoch_metrics` (%) đúng theo giao thức đánh giá của G-NSR; phần **Cross-Domain** chọn duy nhất 1 checkpoint/seed theo FewRel `dev` F1 rồi đánh giá 1 lần trên tập test đích.

### 3.1. Kết quả chính In-Domain trên Wiki-ZSL & FewRel (Đối chiếu Table 2 & Table 3)

| Setting | Phiên bản | Wiki-ZSL P. | Wiki-ZSL R. | Wiki-ZSL F1 | FewRel P. | FewRel R. | FewRel F1 | Avg. F1 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$m = 5$** | Paper gốc | 92.92 | 93.16 | 93.04 | 97.53 | 97.47 | 97.50 | 95.27 |
| **$m = 5$** | Tự chạy | 92.30 | 92.44 | **92.37** | 97.04 | 96.79 | **96.92** | **94.64** |
| **$m = 5$** | *Chênh lệch* | *-0.62* | *-0.72* | *-0.67* | *-0.49* | *-0.68* | *-0.58* | *-0.63* |
| **$m = 10$** | Paper gốc | 89.88 | 89.88 | 89.88 | 91.59 | 90.85 | 91.22 | 90.55 |
| **$m = 10$** | Tự chạy | 89.51 | 89.04 | **89.27** | 92.11 | 91.87 | **91.99** | **90.63** |
| **$m = 10$** | *Chênh lệch* | *-0.37* | *-0.84* | *-0.61* | *+0.52* | *+1.02* | *+0.77* | *+0.08* |
| **$m = 15$** | Paper gốc | 82.31 | 81.12 | 81.71 | 88.58 | 87.62 | 88.10 | 84.91 |
| **$m = 15$** | Tự chạy | 83.49 | 83.23 | **83.36** | 87.66 | 86.20 | **86.91** | **85.14** |
| **$m = 15$** | *Chênh lệch* | *+1.18* | *+2.11* | *+1.65* | *-0.92* | *-1.42* | *-1.19* | *+0.23* |
| **Trung bình F1** | Paper gốc | — | — | 88.21 | — | — | 92.27 | 90.24 |
| **Trung bình F1** | Tự chạy | — | — | **88.33** | — | — | **91.94** | **90.14** |
| **Trung bình F1** | *Chênh lệch* | — | — | *+0.12* | — | — | *-0.33* | *-0.10* |

- **Trung bình chung cả 6 settings ($m \in \{5, 10, 15\}$ trên 2 datasets — đối chiếu cột Avg. ở Table 3):** Paper gốc = **90.24**, Tự chạy = **90.14** (chênh lệch **-0.10** theo số làm tròn 2 chữ số thập phân).

### 3.2. Kết quả Ablation Study trên FewRel $m = 15$ (Đối chiếu Table 4)

| Phương pháp | Paper P. | Paper R. | Paper F1 | Tự chạy P. | Tự chạy R. | Tự chạy F1 | Chênh lệch F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G-NSR (Full)** | 88.58 | 87.62 | 88.10 | 87.66 | 86.20 | **86.91** | *-1.19* |
| `- w/o Duality` | 84.46 | 82.92 | 83.67 | 84.99 | 83.33 | **84.14** | *+0.47* |
| `- w/o Type Constraints` | 85.06 | 82.90 | 83.96 | 83.06 | 80.67 | **81.84** | *-2.12* |
| `- w/o Implication Loss` | 86.33 | 84.13 | 85.21 | 87.40 | 84.48 | **85.87** | *+0.66* |
| `- w/o Neuro-Symbolic Reasoner` | 85.06 | 83.52 | 84.28 | 85.67 | 83.18 | **84.37** | *+0.09* |
| `- w/o Local Perspective` | 84.01 | 82.26 | 83.12 | 84.30 | 83.33 | **83.81** | *+0.69* |

### 3.3. Kết quả mở rộng Cross-Domain: FewRel → NYT & PubMed (Thực nghiệm bổ sung)

*(Thực nghiệm mở rộng riêng của repository, không có trong bài báo gốc: huấn luyện trên FewRel với 75 quan hệ train / 5 quan hệ dev, chọn checkpoint tốt nhất theo FewRel `dev` F1 trung bình **94.94%**, sau đó đánh giá zero-shot 1 lần trên NYT và PubMed qua 5 seeds `0..4`).*

| Chuyển miền (Source → Target) | Setting | Precision (%) | Recall (%) | Macro-F1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| **FewRel → NYT** | $m = 5$ | 93.21 | 92.36 | **92.78** |
| **FewRel → NYT** | $m = 10$ | 86.48 | 85.08 | **85.77** |
| **FewRel → PubMed** | $m = 5$ | 72.74 | 72.72 | **72.70** |
| **FewRel → PubMed** | $m = 10$ | 55.33 | 55.02 | **55.16** |

---

## 4. Lưu trữ Logs & Kiểm chứng kết quả (Proof)

Toàn bộ log và file kết quả đối chứng cho các bảng thực nghiệm ở Mục 3 được lưu trực tiếp trong repository:
- `logs/`: Chứa toàn bộ log chạy (`.log`) và file kết quả chi tiết (`.jsonl` — gồm bản ghi `seed_summary` cho từng seed `0..4` và `m_summary` tổng hợp trung bình) cho cả 3 nhóm thực nghiệm (In-Domain, Ablation, Cross-Domain).
- `logs/scores/`: Chứa file `.csv` ghi nhận điểm từng epoch trên FewRel `dev` và kết quả checkpoint được chọn ở thiết lập Cross-Domain.

*(Lưu ý: Trọng số `checkpoints/` và dữ liệu thô `Datasets/raw/` được loại trừ qua `.gitignore` do giới hạn dung lượng).*

Chạy nhanh lệnh sau ngay sau khi `git clone` để tự động tổng hợp và đối chiếu lại toàn bộ số liệu ở Mục 3 từ các file `.jsonl` trong `logs/`:

```bash
python3 -c "
import glob, json, os
res = {}
for p in sorted(glob.glob('logs/*.jsonl')):
    s = [json.loads(l) for l in open(p) if '\"m_summary\"' in l][-1]
    m = s.get('mean_dev_selected_metrics') or s['mean_best_epoch_metrics']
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
pip install -r requirements.txt
```

*(Nếu cần cài PyTorch theo đúng phiên bản CUDA trên máy, cài `torch==2.3.0` từ index wheel CUDA 12.1 trước hoặc kèm theo `requirements.txt`).*

Kiểm tra nhanh GPU và các thư viện:

```bash
python -c "import torch, transformers; print('torch:', torch.__version__, '| transformers:', transformers.__version__, '| cuda:', torch.cuda.is_available())"
```

### 5.2. Dữ liệu & Base Model

Thư mục `Datasets/` đã chứa sẵn các split chuẩn và prompt cho cả In-Domain và Cross-Domain:
- `Datasets/wikizsl/` và `Datasets/fewrel/`: các tập `unseen_{5,10,15}/seed_{0..4}/{train,dev,test}.json` cùng `wikizsl_prompts.json`, `fewrel_prompts.json`.
- `Datasets/fewrel/cross_domain/`, `Datasets/nyt/`, `Datasets/pubmed/` và `Datasets/cross_domain_manifest.json`: các tập split và prompt cho thiết lập Cross-Domain.

Nếu muốn tải lại dữ liệu thô (`Datasets/raw/`) và tái tạo toàn bộ split Cross-Domain vào `./Datasets/`, chạy:

```bash
python preprocess_cross_domain.py
```

*Lưu ý về backbone:* Mô hình `google-bert/bert-base-uncased` sẽ được tự động tải từ HuggingFace Hub ở lần chạy đầu tiên. Nếu gặp lỗi kết nối khi tải, bạn có thể tải thủ công mô hình về thư mục local và truyền đường dẫn đó vào tham số `--encoder_name`.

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

#### Chế độ chọn checkpoint theo tập `dev` (`--select_by_dev`)

Để chọn epoch tốt nhất trên `dev` cho từng seed rồi đánh giá checkpoint đó 1 lần trên `test` (checkpoint lưu tại `./checkpoints/in_domain_dev/`):

```bash
python main.py \
  --encoder_name="google-bert/bert-base-uncased" \
  --dataset="fewrel" \
  --num_unseen_labels="unseen_15" \
  --select_by_dev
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

Huấn luyện trên FewRel (75 quan hệ train / 5 quan hệ dev), chọn checkpoint tốt nhất theo FewRel `dev` F1 (lưu tại `./checkpoints/cross_domain_dev5/`), và đánh giá trên cả PubMed và NYT với $m \in \{5, 10\}$ (kết quả lưu vào `./logs/` và `./logs/scores/`):

```bash
python main.py \
  --encoder_name="google-bert/bert-base-uncased" \
  --dataset="fewrel" \
  --cross_domain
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
