# Dùng nhiều model với một API Key

## Dùng XingchiAPI tự động

Nếu đã có cả Astra và Sol, chọn **XingchiAPI · Tự động** rồi bấm **Test AI** để xem model nào đang hoạt động. Tool gộp các model dùng cùng Web URL và API Key. Cấu hình cũ chọn Sol hoặc Astra đều vào cùng mục này.

Để thêm model cho key đang có, làm theo các bước sau.

1. Mở lại tool, vào **API / Model**, chọn Xingchi và bấm **Cập nhật model → Lấy danh sách model**.
2. Giữ dấu tích ở `gpt-6.1-sol` và tích thêm `gpt-6.3-astra`. Nếu web không trả danh sách, nhập cả hai tên vào ô **Model**, cách nhau bằng dấu phẩy.
3. Bấm **Lưu trên máy** để dùng ngay với key hiện có. Model bổ sung chỉ dùng trên máy này khi dòng API tương ứng còn hoạt động. Muốn chia sẻ cho các máy khác, dùng **Lưu lên Sheet** sau khi thiết lập bên dưới.
4. Chọn **XingchiAPI · Tự động**. Di chuột lên mục này để xem thứ tự ưu tiên.

Mỗi video, tool thử `gpt-6.3-astra` trước. Nếu Astra gặp lỗi, tool thử `gpt-6.1-sol`. Nếu Astra chỉ đọc được chữ, tool có thể dùng Astra cho chữ và Sol cho ảnh. Nhật ký ghi rõ model cho từng phần **TEXT** và **VISION**.

## Thêm API mới

Chọn **Thêm API**, điền **Tên**, **API Key**, **Web URL** và **Model**. Có thể tích nhiều model hoặc nhập tay. **Lưu lên Sheet** ghi một dòng cho key này, ví dụ ô `model` chứa `gpt-6.1-sol, gpt-6.3-astra`. Các API khác XingchiAPI hiển thị từng model riêng. **Cập nhật model** chỉ sửa ô model của dòng đã chọn. Nếu đã triển khai bản cũ, cần cập nhật mã và triển khai phiên bản mới ở bước 3 và 5.

Mỗi video bắt đầu bằng AI đã chọn. Khi API lỗi, tool thử các model cùng key trên cùng web, rồi key khác cùng web, API khác và cuối cùng là AGY. Nếu chọn AGY, tool thử AGY trước, sau đó mới đến API đã chọn. Bật **Strict** để giới hạn trong lựa chọn hiện tại. Với XingchiAPI, tool vẫn thử các model cùng URL và key rồi dừng nếu cả nhóm gặp lỗi.

## Thời gian chờ khi phân tích video

Khi phân tích chữ (TEXT) hoặc hình (VISION), tool chờ tối đa **10 phút liên tiếp không nhận dữ liệu**. Khi AI bắt đầu gửi kết quả, mỗi phần dữ liệu mới sẽ tính lại khoảng chờ. Tool tiếp tục ngay khi nhận đủ câu trả lời. Nhật ký báo thời gian đã chờ mỗi phút mà không gửi lại yêu cầu.

Bước kiểm tra đầu bài chỉ gửi một câu ngắn hoặc ảnh mẫu, với thời gian chờ đọc tối đa 30 giây mỗi lần. Khi gửi yêu cầu phân tích, thời gian kết nối và gửi dữ liệu là 15 giây cho chữ và 45 giây cho hình. Nếu máy chủ từ chối yêu cầu hoặc tự ngắt sớm, hãy xem mã HTTP hoặc thông báo kết nối trong nhật ký.

## Bật ghi API vào Google Sheet

Thiết lập một lần cho Sheet đã kết nối. Khi chưa cấu hình, nút **API Sheet** vẫn đọc CSV cũ. Ứng dụng chỉ ghi key qua Apps Script đã xác thực.

1. Trong Google Drive, đặt quyền truy cập chung của Sheet API thành **Bị hạn chế** và dừng xuất bản lên web nếu có. Chỉ chia sẻ cho người được phép dùng key. Nếu từng công khai key, hãy thay key đó.
2. Dùng đúng tab API hiện có với tiêu đề `name`, `api`, `url`, `model`. Có thể thêm `id`, `enabled`, `status`. Nên dùng ID riêng và giữ nguyên ID nếu đổi key hoặc model trên Sheet.
3. Cập nhật dự án Apps Script đang dùng bằng [google_apps_script_sync.gs](google_apps_script_sync.gs). Giữ nguyên mã riêng `SYNC_SECRET` của hệ thống cũ. Tài khoản triển khai cần có quyền chỉnh sửa Sheet API. Không cần chạy `setupSheets` cho Sheet API.
4. Vào **Project Settings → Script Properties** và thêm ba thuộc tính sau.

   | Thuộc tính | Giá trị |
   |---|---|
   | `API_POOL_SHEET_ID` | ID trong đường dẫn Sheet, nằm giữa `/d/` và `/edit` |
   | `API_POOL_GID` | Số sau `gid=` của tab API, mặc định `0` |
   | `API_POOL_SECRET` | Mã ngẫu nhiên dài, khác `SYNC_SECRET` |

5. Vào **Deploy → Manage deployments → Edit → New version → Deploy**, cấp quyền Drive và Sheets khi Google yêu cầu. Dùng Web App chạy bằng tài khoản chủ triển khai và cho phép ứng dụng máy tính truy cập.
6. Trên mỗi máy, đặt biến môi trường `REVIEW_API_POOL_SECRET` hoặc thêm trường `api_pool_secret` vào `config.json` với giá trị trùng `API_POOL_SECRET`. Nếu dùng URL triển khai khác đường dẫn đồng bộ hiện có, thêm `api_pool_web_app_url` là URL kết thúc bằng `/exec`. Giữ kín file cấu hình vì có chứa key.
7. Mở lại ứng dụng, bấm **API Sheet** để kiểm tra đọc, rồi **Thêm API** để ghi. Khi có mã riêng, ứng dụng luôn đọc và ghi qua Apps Script.
