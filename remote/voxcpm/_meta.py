"""Lớp Linear/Embedding dựng trên thiết bị "meta": KHÔNG cấp RAM.

Bản gốc dựng cả model bằng float32 ngẫu nhiên (~9 GB RAM) rồi mới nạp weight 4,6 GB đè
lên. Máy khách 16 GB RAM không chịu nổi. Ở đây chỉ dựng khung, weight được GÁN thẳng từ
file safetensors (xem `model.VoxCPM2Model.from_local`).

Dùng lớp riêng chứ không vá `torch.nn.Linear`: vá toàn cục thì engine khác đang nạp model
ở luồng bên cạnh cũng bị biến thành model rỗng.
"""

from torch import nn


class MetaLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias, device="meta")

    def reset_parameters(self) -> None:
        """Không khởi tạo: vừa thừa, vừa gọi torch._dynamo mà bản đóng gói không có."""


class MetaEmbedding(nn.Embedding):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__(num_embeddings, embedding_dim, device="meta")

    def reset_parameters(self) -> None:
        """Không khởi tạo: vừa thừa, vừa gọi torch._dynamo mà bản đóng gói không có."""
