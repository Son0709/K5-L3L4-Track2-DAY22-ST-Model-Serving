# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: ST (1 người) · Máy: Intel Core i5-11400H, 15,7 GB RAM (WSL2 được cấp ~7,6 GB), NVIDIA RTX 3050 Ti Laptop 4 GB, Windows 11 + WSL2 Ubuntu · Engine + phiên bản: llama.cpp b12977 (llama-server, bản Linux CUDA 12.8)
Model: Qwen3-1.7B (GGUF của unsloth; máy 16 GB RAM nhưng GPU chỉ 4 GB, dùng tier `8gb` thay cho Qwen3-8B của đề) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server (llama.cpp b12977, CUDA) với **Qwen3-1.7B-Q4_K_M**, `-np 1`, prompt đặt khối system + tool cố định ở đầu. Ở SLO TTFT p95 ≤ 2 s và ITL ≤ 100 ms, knee của `-np 1` là **2,653 req/s** (p95 TTFT 1,19 s, ITL p50 11 ms), goodput cao nhất 2,22 req/s. Q4_K_M qua cả cửa 1 (KLD 0,0228; top-1 90,6 %) lẫn cửa 3 (21/30, không tụt so với BF16), nhưng top-1 chỉ hơn ngưỡng 90 % một chút; nếu cần biên an toàn rộng hơn thì dùng Q8_0 (qua gate với KLD 0,0012), đổi lại decode chậm hơn 1,43 lần (78,7 so với 112,7 t/s). `-np 2` và `-np 4` có knee thấp hơn (1,99 req/s) và ITL cao hơn, nên thêm slot không đáng trên máy này.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 2.653 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

**Dự đoán (viết trước khi đo):** Qwen3-1.7B có 28 layer × 8 kv_heads × head_dim 128 → 114.688 B/token ở f16 (448 MiB tại `-c 4096`), và 60.928 B/token ở q8_0 (238 MiB). Chúng tôi đoán server báo lệch ≤ 2 % (Qwen3 là GQA chuẩn, không sliding window), và q8_0 giảm KV gần một nửa.

**Kết quả:** bytes/token = 2 × layers × kv_heads × head_dim × 2 byte. Qwen3-0.6B và 1.7B: 114.688 B (28 × 8 × 128); 4B và 8B: 147.456 B (36 × 8 × 128); 14B: 163.840 B (40 × 8 × 128). Với Qwen3-1.7B ở `-c 4096`: tính 448,00 MiB, llama-server báo 448,0 MiB (f16); với KV q8_0 (`-ctk q8_0 -ctv q8_0 -fa on`) tính 238,00 MiB, server báo 238,0 MiB. Lệch 0 %, đúng dự đoán: Qwen3 là attention chuẩn (GQA), không có sliding window hay layer tuyến tính, nên công thức đúng nguyên. q8_0 giảm KV khoảng 47 %. Dòng `llama_kv_cache: size = …` chỉ in khi chạy với `-v`, và lượt in đầu 0,00 MiB là lượt thử "fit"; số trên lấy từ lượt cấp phát thật.

## 2 · Thứ tự prompt

**Dự đoán (viết trước khi đo):** A giữ được gần hết prefix trong cache (cache_n ≈ 2.990, prompt_n chỉ vài chục token) nên TTFT thấp. B đổi token ở đầu prompt mỗi lượt nên cache_n gần 0 và TTFT bằng một lượt prefill lạnh, chậm hơn A ít nhất 20 lần. `--cache-reuse 256` giúp được B một phần vì chunk còn lại giống nhau (dự đoán này có thể sai: cần đối chiếu với cache_n thật).

**Kết quả** (Qwen3-1.7B Q4_K_M, `-np 1`, 20 lượt, CUDA): TTFT trung vị A **33 ms** (cache_n 2.990, chỉ tính lại 42 token), B **3.127 ms** (cache_n 14, tính lại 3.018 token), B với reuse 256 **3.147 ms** (cache_n 14). B chậm hơn A khoảng 95 lần, nên nửa đầu dự đoán đúng. Nửa sau **sai**: `--cache-reuse 256` không cứu được B. Trong b12977, vòng reuse chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt, nên một token giờ đã đổi ở đầu chặn mọi khớp phía sau (cache_n vẫn 14).

Thí nghiệm `--trim-demo` (bỏ một đoạn đầu thay vì đổi token): với reuse 256, prompt mới có cache_n 3.002 và prompt_n 1, TTFT 365 ms; với reuse 0 cache_n chỉ 3, prompt_n 3.000, TTFT 1.279 ms. Reuse chỉ có tác dụng khi prompt mới *bỏ bớt* một đoạn. Hai điểm bất thường: vài lượt đầu của B·reuse 256 có TTFT thấp hơn hẳn (1.145–1.471 ms) dù cache_n vẫn 14–16, chúng tôi chưa giải thích được (có thể do xung nhịp GPU); và trong trim-demo, TTFT của request `new` ở reuse 0 (1.279 ms) cao hơn `old` (989 ms), nên số trim-demo chỉ đọc theo cache_n/prompt_n.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

**Dự đoán (viết trước khi đo):** Q4_K_M decode nhanh hơn Q8_0 khoảng 1,4–1,8 lần (decode bị giới hạn bởi băng thông bộ nhớ), prefill gần như không đổi. Q8_0 mean KLD ≈ 0,001, top-1 ≈ 98 %. Q4_K_M mean KLD ≈ 0,03, top-1 ≈ 91–93 %, tụt 0–2 câu tiếng Việt, tức là sát ngưỡng nhưng qua gate.

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ 0,05; trùng token đầu ≥ 90 %; tụt điểm tiếng Việt ≤ 5 điểm % so với BF16. Lý do: trợ lý trả lời ngắn, có tra công cụ và số liệu thật, nên chỉ chấp nhận quant giữ phân phối gần BF16; 5 điểm % tương đương 1–2 câu trên 30 task.

Đo trên GPU RTX 3050 Ti (llama-bench, lặp 5 lần, mean ± stddev), KLD 8 chunk × 512 token so với base logits BF16 do chúng tôi tự tính (`--base-model`):

| Bản | GiB | tg t/s | pp t/s | mean KLD | top-1 % | VN /30 | Gate |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M | 1,03 | 112,7 ± 0,7 | 4.549 | 0,0228 | 90,6 | 21 | qua |
| Qwen3-1.7B-Q8_0 | 1,71 | 78,7 ± 0,4 | 4.398 | 0,0012 | 97,0 | 22 | qua |
| Qwen3-1.7B-BF16 | 3,21 | 44,8 ± 0,1 | 3.112 | 0 | 100 | 21 | qua |

Quant tăng tốc decode (44,8 → 78,7 → 112,7 t/s; Q4_K_M nhanh hơn Q8_0 khoảng 1,43 lần), không tăng tốc prefill giữa Q4_K_M và Q8_0 (4.549 so với 4.398 t/s, chênh trong mức nhiễu; BF16 thấp hơn, 3.112). Cả ba bản qua gate, nhưng Q4_K_M chỉ hơn ngưỡng top-1 90 % một chút (90,6 %) và KLD ở phân vị 99 là 0,25, nên đây là bản sát biên. Điểm tiếng Việt 21/22/21 trên 30 câu không phân biệt được các bản: chênh 1 câu nằm trong nhiễu.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**Dự đoán (viết trước khi đo):** máy chỉ có CPU i5-11400H và GPU 4 GB (llama.cpp bản CPU hoặc GPU tuỳ bản cài), nên tính toán là nút cổ chai và thêm slot không tăng thông lượng: `-np 1` hoặc `-np 2` cho knee cao nhất, `-np 4` chỉ làm ITL tệ hơn. Knee dự kiến cỡ 0,5–1,5 req/s. Với 1.7B Q4_K_M, decode dự kiến cỡ 15–30 token/s trên CPU nên ITL ≤ 100 ms có thể đạt ở `-np 1` nhưng vượt khi thêm slot; nếu vượt thì ghi rõ trong báo cáo.

**Kết quả** (Qwen3-1.7B-Q4_K_M, GPU, open-loop Poisson, 20 request mỗi mức, cùng một chuỗi đến cho mọi mức, prefix chung đã được warm-up vào mọi slot, `-fit off`, `--n-predict 32`, `-c = 4096 × -np`). SLO ghi trước khi đo: TTFT p95 ≤ 2 s, ITL ≤ 100 ms. Rate chọn tay (0,4 → 3,98 req/s) và dùng chung cho cả ba mức `-np`.

| `-np` | p95 TTFT (s) tại rate 1,327 / 1,99 / 2,653 / 3,316 / 3,98 | Knee (req/s) | ITL p50 (ms) | Goodput max (req/s) |
|---|---|---|---|---|
| 1 | 0,82 / 0,87 / **1,23** / 2,05 / 2,67 | **2,653** | 11 → 12 | 2,20 |
| 2 | 1,80 / **1,81** / 2,31 / 2,83 / 4,60 | **1,99** | 13 → 22 | 1,77 |
| 4 | 1,16 / **1,21** / 2,32 / 5,30 / – | **1,99** | 15 → 26 | 1,76 |

Knee là rate cao nhất còn dưới SLO và hàng chờ không dài ra: ở `-np 1`, mức 3,316 req/s cho p95 2,05 s (vượt SLO) và hàng chờ dài ra. Thêm slot không giúp được gì: `-np 1` có knee cao nhất (2,653) và goodput cao nhất (2,20 req/s), `-np 2` và `-np 4` đều dừng ở 1,99 req/s với goodput thấp hơn (1,77 và 1,76), và ITL chậm hơn khi tải cao (11 → 12 ms so với 13 → 22 ms và 15 → 26 ms), vì một GPU 4 GB đã gần hết sức tính ở một slot. ITL không vượt 100 ms ở bất kỳ mức nào. Dự đoán trước khi đo đúng ở nửa đầu (`-np 1` hoặc `-np 2` tốt nhất, thêm slot không tăng thông lượng) và **sai** ở con số: knee thực tế 2,65 req/s, cao hơn nhiều so với dự đoán 0,5–1,5 req/s. Dự đoán "`-np 4` chỉ làm ITL tệ hơn" gần đúng: knee thấp hơn `-np 1` và ITL cao hơn.

Hai điều cần đọc kèm: (1) kết quả của `-np 2` và `-np 4` dao động giữa các lần chạy. Ở lần chạy trước (rate tự chọn, `-fit off`) `-np 2` cho knee 2,653 (p95 1,21 s tại 2,653 req/s) còn lần này 1,99 (p95 2,31 s), nên với 20 request mỗi mức, thứ tự giữa `-np 2` và `-np 4` không đáng tin; chỉ kết luận "`-np 1` không thua" là có cơ sở. Ở `-np 4`, mức 0,6 req/s cho p95 1,71 s trong khi mức 0,8 chỉ 0,93 s: răng cưa của 20 request, không phải xu hướng. (2) Lần chạy đầu với `-fit` mặc định (`results/sweep_fit_on.json`) llama-server tự giảm xuống 21/29 layer trên GPU để chừa 1 GiB VRAM trống (xác nhận bằng log `-v`), nên `-np 4` khi đó có request đơn 2,24 s và ITL 101 ms; đó là hiệu ứng cấu hình, không phải của bốn slot. Ở một lần chạy `-fit off` trước đó, request đơn của `-np 4` có TTFT 1,23 s, nhưng lần này chỉ 0,76 s; chúng tôi không tái lập được hiện tượng đó và chưa xác định nguyên nhân (nghi do GPU dùng chung với Windows hoặc VRAM sát giới hạn, chưa kiểm chứng).

![Knee](../results/sweep.svg)

## Giới hạn

- **Model nhỏ hơn đề:** Qwen3-1.7B thay cho 8B; với 8B mỗi request lâu hơn nhiều nên knee thấp hơn, và thứ tự các `-np` có thể khác.
- **Môi trường đo:** chạy trong WSL2 Ubuntu với GPU RTX 3050 Ti 4 GB (VRAM trống khoảng 3,3 GB vì Windows cũng dùng GPU), không phải máy gốc macOS của đề; các số GPU này không so được với số CPU. Máy còn chạy các tiến trình khác lúc tải model nên số có thể nhiễu.
- **Dao động giữa các lần chạy:** knee của `-np 2` và `-np 4` thay đổi giữa hai lần chạy (xem mục 4), và một hiện tượng TTFT cao của `-np 4` không tái lập được; chưa đo `-np 8`.
- **Quant của unsloth** có thể là quant động (UD), không hoàn toàn giống quant chuẩn của llama.cpp. Base logits do chúng tôi tự tính từ BF16 cùng nguồn (`--base-model`), không phải file của GV.
- **Tập KLD nhỏ:** 8 chunk × 512 token văn bản LogiX tự sinh. Top-1 của Q4_K_M (90,6 %) chỉ hơn ngưỡng 90 % một chút nên kết luận "qua gate" nhạy với tập này.
- **30 task tiếng Việt** chỉ đủ thấy chênh lệch lớn; 21/22/21 không phân biệt được các bản. Cả ba bản chỉ đạt khoảng 70 %.
- **Số lần lặp:** `llama-bench` lặp 5 lần; mỗi mức rate chỉ 20 request nên p95 là giá trị thứ 19 và có răng cưa. Sweep chỉ đo Q4_K_M, không đo Q8_0.
- **Task 2:** vài lượt đầu của B·reuse 256 có TTFT thấp bất thường (1.145–1.471 ms) chưa giải thích được.
- **Chưa đo:** cửa 2 (context dài) và các phần tuỳ chọn.
