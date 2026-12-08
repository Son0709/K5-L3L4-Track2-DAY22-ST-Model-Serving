# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: [điền tên, 1–3 người] · Máy: [điền chip, RAM, GPU nếu có] · Engine + phiên bản: [điền, ví dụ llama.cpp b12977]
Model: [điền, ví dụ Qwen3-8B] · Ngày đo: [điền]

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ [điền] s · ITL ≤ [điền] ms | |

## 1 · KV calculator

**Dự đoán (viết trước khi đo):** Qwen3-8B có 36 layer × 8 kv_heads × head_dim 128 → 147.456 B/token ở f16 (576 MiB tại `-c 4096`), và 78.336 B/token ở q8_0 (306 MiB). Chúng tôi đoán server báo lệch ≤ 2 % (Qwen3 là GQA chuẩn, không sliding window), và q8_0 giảm KV gần một nửa.

[điền: bytes/token của ba config, công thức đã dùng, và so sánh với số llama-server báo ở cùng -c. Lệch bao nhiêu, vì sao.]

## 2 · Thứ tự prompt

**Dự đoán (viết trước khi đo):** A giữ được gần hết prefix trong cache (cache_n ≈ 2.990, prompt_n chỉ vài chục token) nên TTFT thấp. B đổi token ở đầu prompt mỗi lượt nên cache_n gần 0 và TTFT bằng một lượt prefill lạnh, chậm hơn A ít nhất 20 lần. `--cache-reuse 256` giúp được B một phần vì chunk còn lại giống nhau (dự đoán này có thể sai: cần đối chiếu với cache_n thật).

[điền: TTFT trung vị của A, B (reuse 0), B (reuse 256) và cache_n. Trước khi đo bạn dự đoán gì? Kết quả có khác dự đoán không, vì sao?]

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

**Dự đoán (viết trước khi đo):** Q4_K_M decode nhanh hơn Q8_0 khoảng 1,4–1,8 lần (decode bị giới hạn bởi băng thông bộ nhớ), prefill gần như không đổi. Q8_0 mean KLD ≈ 0,001, top-1 ≈ 98 %. Q4_K_M mean KLD ≈ 0,03, top-1 ≈ 91–93 %, tụt 0–2 câu tiếng Việt, tức là sát ngưỡng nhưng qua gate.

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): [điền ba ngưỡng và một câu lý do]

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

**Dự đoán (viết trước khi đo):** máy chỉ có CPU i5-11400H và GPU 4 GB, nên tính toán là nút cổ chai và thêm slot không tăng thông lượng: `-np 1` hoặc `-np 2` cho knee cao nhất, `-np 4` chỉ làm ITL tệ hơn. Knee rất thấp (cỡ vài phần mười req/s). Với 8B, ITL mặc định ≤ 100 ms (10 token/s) có thể vượt ngay cả ở `-np 1`; nếu vậy goodput bằng 0 và phải nói rõ trong báo cáo.

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
