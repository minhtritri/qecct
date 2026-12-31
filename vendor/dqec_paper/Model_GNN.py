"""Bộ giải mã message-passing trên đồ thị qubit-check của mã toric."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ECC_GNN(nn.Module):
    """GNN truyền thông điệp giữa nút qubit và nút parity-check."""

    def __init__(self, args):
        super().__init__()
        code = args.code
        self.no_g = args.no_g
        self.num_qubits = code.n
        self.num_checks = code.pc_matrix.size(0)
        self.hidden_size = args.d_model

        # H[i, j] = 1 khi check i nối với qubit j.
        incidence = (code.pc_matrix > 0).float()
        self.register_buffer("incidence", incidence)
        self.register_buffer("incidence_t", incidence.transpose(0, 1).contiguous())
        self.register_buffer(
            "check_degree", incidence.sum(dim=1).clamp_min(1).view(1, -1, 1)
        )
        self.register_buffer(
            "qubit_degree", incidence.sum(dim=0).clamp_min(1).view(1, -1, 1)
        )

        # Ước lượng ban đầu lỗi vật lý từ syndrome, giống nhánh phụ của QECCT.
        hidden_noise = 5 * self.num_qubits
        self.syn_to_noise = nn.Sequential(
            nn.Linear(self.num_checks, hidden_noise),
            nn.GELU(),
            nn.Linear(hidden_noise, hidden_noise),
            nn.GELU(),
            nn.Linear(hidden_noise, self.num_qubits),
        )

        # Vector đặc trưng riêng cho từng qubit và từng phép kiểm tra.
        self.qubit_embedding = nn.Parameter(torch.empty(self.num_qubits, self.hidden_size))
        self.check_embedding = nn.Parameter(torch.empty(self.num_checks, self.hidden_size))
        self.noise_projection = nn.Linear(1, self.hidden_size)
        self.syndrome_projection = nn.Linear(1, self.hidden_size)

        # Mỗi tầng cập nhật hai loại nút bằng thông điệp từ các láng giềng.
        self.qubit_updates = nn.ModuleList(
            nn.GRUCell(self.hidden_size, self.hidden_size) for _ in range(args.N_dec)
        )
        self.check_updates = nn.ModuleList(
            nn.GRUCell(self.hidden_size, self.hidden_size) for _ in range(args.N_dec)
        )
        self.qubit_to_logit = nn.Linear(self.hidden_size, 1)
        self.magnitude_pred = []

        nn.init.xavier_uniform_(self.qubit_embedding)
        nn.init.xavier_uniform_(self.check_embedding)

    def forward(self, magnitude, syndrome):
        magnitude = self.syn_to_noise(syndrome)
        if self.no_g:
            magnitude = magnitude * 0 + 1
        self.magnitude_pred.append(magnitude)

        batch_size = syndrome.size(0)
        qubits = (
            self.qubit_embedding.unsqueeze(0)
            + self.noise_projection(magnitude.unsqueeze(-1))
        )
        checks = (
            self.check_embedding.unsqueeze(0)
            + self.syndrome_projection(syndrome.unsqueeze(-1))
        )

        # Bình quân thông điệp theo cạnh của ma trận parity-check.
        for update_qubits, update_checks in zip(self.qubit_updates, self.check_updates):
            check_messages = torch.matmul(self.incidence.unsqueeze(0), qubits)
            check_messages = check_messages / self.check_degree
            qubit_messages = torch.matmul(self.incidence_t.unsqueeze(0), checks)
            qubit_messages = qubit_messages / self.qubit_degree

            next_qubits = update_qubits(
                qubit_messages.reshape(-1, self.hidden_size),
                qubits.reshape(-1, self.hidden_size),
            ).reshape(batch_size, self.num_qubits, self.hidden_size)
            next_checks = update_checks(
                check_messages.reshape(-1, self.hidden_size),
                checks.reshape(-1, self.hidden_size),
            ).reshape(batch_size, self.num_checks, self.hidden_size)
            qubits, checks = next_qubits, next_checks

        return self.qubit_to_logit(qubits).squeeze(-1)

    def loss(self, z_pred, z_true):
        loss_physical = F.binary_cross_entropy_with_logits(z_pred, 1 - z_true)
        loss_initial = F.binary_cross_entropy_with_logits(
            self.magnitude_pred[0], 1 - z_true
        )
        self.magnitude_pred = []
        return loss_physical, loss_initial
