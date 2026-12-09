# P06 — Kết quả đối chiếu và phân xử

Bộ P06 canonical dùng dự đoán từ `p02-rerun-20261127`. Mẫu gồm 24 bình luận được chọn trong các ca có sai khác so với nhãn tham chiếu, với 12 bình luận có emoji Unicode và 12 bình luận không có. Mỗi bình luận có hai lượt chấm A/B, tổng cộng 48 lượt.

## Trước phân xử

Hai bản trùng mã chính ở **40/48 lượt (83,33%)**, với **Cohen’s κ = 0,773**. Có **18/24 ca** trùng mã ở cả A và B. Tám lượt bất đồng thuộc sáu ca. Chỉ số mô tả mức trùng giữa bản Reviewer 3 và bản người dùng rà soát từ bản nháp có hỗ trợ AI trên mẫu đã chọn. Điều kiện chấm độc lập giữa hai người chưa được xác lập.

## Quyết định phân xử

| Ca | Dòng | Mã bản rà trước phân xử | Mã R3 | Mã cuối | Lý do |
| --- | --- | --- | --- | --- | --- |
| can-05 | A, B | FIGURATIVE | LABEL_OVERLAP | FIGURATIVE | “Ngày đó … thì đẹp” đặt ra một giả định về quá khứ và thể hiện tiếc nuối gián tiếp. |
| can-09 | A | LABEL_OVERLAP | EMOJI | LABEL_OVERLAP | “Chuẩn bà ơi” thể hiện đồng tình, còn “sến sến” và “kì kì” gợi ngượng. Emoji nhấn mạnh sắc thái đã có trong câu. |
| can-11 | A, B | LABEL_OVERLAP | EMOJI | LABEL_OVERLAP | “Xin đấy” trực tiếp thể hiện mong muốn. 🙏🏻 nhấn mạnh lời cầu xin và cũng có thể gợi sắc thái cảm ơn. |
| can-14 | B | FIGURATIVE | LABEL_OVERLAP | LABEL_OVERLAP | “Xem mãi” và “lại dừng” gợi thất vọng. “Đm xem mãi” cũng thể hiện sự bực bội vì phải chờ. |
| can-19 | A | LABEL_OVERLAP | CONTEXT | LABEL_OVERLAP | “Sự thật!” có thể là lời xác nhận đồng tình với thông tin được nhắc đến, giải thích vì sao A thêm `approval` bên cạnh `realization`. |
| can-20 | B | LABEL_OVERLAP | EMOJI | LABEL_OVERLAP | “Gì vậy” có thể biểu đạt tò mò lẫn bối rối. 🤨 nhấn mạnh sự bối rối trong cách đọc đã chốt. |

## Sau phân xử

Workbook đã lưu có đủ **48 lượt hợp lệ**, với **8/8 lượt phân xử khớp các quyết định** ở trên. Nhãn thiếu và nhãn thừa ở cả 48 lượt khớp với nhãn tham chiếu và dự đoán A/B trong tab `Cases`.

Tổng số lượt theo mã cuối gồm `LABEL_OVERLAP` 23, `EMOJI` 8, `FIGURATIVE` 8, `MATCH` 3, `CONTEXT` 2, `NEGATION` 2 và `UNCLEAR` 2. Đây là số lượt chấm trên mẫu ca đã chọn.

## Tệp nguồn

| Tệp | SHA-256 |
| --- | --- |
| [Workbook đã phân xử](P06_ADJUDICATED.xlsx) | `0d5b96198e3fdca39ea2713643baf01f596f2fc5c873a14af82e0a56c5058509` |
| [Bản Reviewer 3](P06_R3_da_dien.xlsx) | `ea4baf3deb575bbd5781b265ae46528dc077a48fdf7684679b31e41bc61fd725` |
