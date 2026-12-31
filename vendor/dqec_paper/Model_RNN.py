"""Bộ giải mã GRU dùng chung dữ liệu và hàm loss với QECCT Transformer."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ECC_RNN(nn.Module):
    """GRU xử lý lần lượt các nút qubit và phép đo syndrome."""

    def __init__(self, args, dropout=0.0):
        super().__init__()
        code = args.code
        self.no_g = args.no_g
        self.num_qubits = code.n
        self.num_checks = code.pc_matrix.size(0)

        # Ước lượng lỗi ban đầu từ toàn bộ syndrome, giống nhánh phụ của QECCT.
        hidden_noise = 5 * self.num_qubits
        self.syn_to_noise = nn.Sequential(
            nn.Linear(self.num_checks, hidden_noise),
            nn.GELU(),
            nn.Linear(hidden_noise, hidden_noise),
            nn.GELU(),
            nn.Linear(hidden_noise, self.num_qubits),
        )

        # Mỗi vị trí có vector học được. Thứ tự chuỗi: qubit trước, check sau.
        self.node_embedding = nn.Parameter(
            torch.empty(self.num_qubits + self.num_checks, args.d_model)
        )
        self.recurrent = nn.GRU(
            input_size=args.d_model,
            hidden_size=args.d_model,
            num_layers=args.N_dec,
            batch_first=True,
            dropout=dropout if args.N_dec > 1 else 0.0,
        )
        self.node_to_scalar = nn.Linear(args.d_model, 1)
        self.out_fc = nn.Linear(self.num_qubits + self.num_checks, self.num_qubits)
        self.magnitude_pred = []

        nn.init.xavier_uniform_(self.node_embedding)

    def forward(self, magnitude, syndrome):
        # Nhánh đầu dự đoán noise vật lý ban đầu từ syndrome.
        magnitude = self.syn_to_noise(syndrome)
        if self.no_g:
            magnitude = magnitude * 0 + 1
        self.magnitude_pred.append(magnitude)

        # Mã hóa mỗi nút bằng giá trị của nó nhân với embedding vị trí.
        node_values = torch.cat([magnitude, syndrome], dim=-1).unsqueeze(-1)
        sequence = node_values * self.node_embedding.unsqueeze(0)
        recurrent_output, _ = self.recurrent(sequence)
        node_scores = self.node_to_scalar(recurrent_output).squeeze(-1)
        return self.out_fc(node_scores)

    def loss(self, z_pred, z_true):
        # Cùng hai loss vật lý/noise-estimate như model Transformer.
        loss_physical = F.binary_cross_entropy_with_logits(z_pred, 1 - z_true)
        loss_initial = F.binary_cross_entropy_with_logits(
            self.magnitude_pred[0], 1 - z_true
        )
        self.magnitude_pred = []
        return loss_physical, loss_initial
