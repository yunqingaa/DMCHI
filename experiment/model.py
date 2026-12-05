import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import numpy as np
import warnings
import os

warnings.filterwarnings('ignore')

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HIDDEN_DIM = 256
OUT_DIM = 128
HEADS = 1
DROPOUT = 0.1
LR = 1e-3
CLUSTER_NUM = 5
NU = 1.0
GAMMA1 = 1.0
GAMMA2 = 0.2
GAMMA3 = 0.01
PRETRAIN_EPOCHS = 20
WARMUP_EPOCHS = 10
KMEANS_UPDATE_EVERY = 10
CONSTRAINT_MARGIN = 0.5


DATASETS = ["Dataset1","Dataset2","Dataset3","Dataset4","Dataset5","Dataset6"]
EPOCHS = 30
CLIP_VALUE = 1.0


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_features, out_features, n_heads=1, is_concat=True, dropout=0.1, alpha=0.2):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.n_heads = n_heads
        self.is_concat = is_concat

        self.W = nn.Linear(in_features, out_features * n_heads, bias=False)
        self.att_src = nn.Parameter(torch.Tensor(1, n_heads, out_features))
        self.att_dst = nn.Parameter(torch.Tensor(1, n_heads, out_features))
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x, adj):
        N = x.size(0)
        H = self.n_heads
        D = self.out_features

        # 投影 (N, H, D)
        h = self.W(x).view(N, H, D)

        # 计算注意力 e_ij (N, N, H)
        e1 = torch.sum(h * self.att_src, dim=-1).unsqueeze(1)  # (N,1,H)
        e2 = torch.sum(h * self.att_dst, dim=-1).unsqueeze(0)  # (1,N,H)
        e = self.leakyrelu(e1 + e2)

        # 掩码：把 adj 变成 (N, N, H)
        adj_mask = adj.unsqueeze(-1).expand(N, N, H)
        e = torch.where(adj_mask > 0, e, -1e9 * torch.ones_like(e))

        # 注意力归一化
        attention = F.softmax(e, dim=-2)  # (N, N, H)
        attention = torch.nan_to_num(attention, 0.0)
        attention = self.dropout(attention)

        # 维度完全对齐
        out = torch.einsum("nij,jhd->nhd", attention, h)  # (N, H, D)

        if self.is_concat:
            return out.reshape(N, H * D)
        else:
            return out.mean(dim=1)

# ===================== 视图自适应融合 =====================
class ViewAttentionFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(3, 1))

    def forward(self, z_cf, z_org, z_per):
        attn_w = F.softmax(self.alpha, dim=0)
        z = attn_w[0] * z_cf + attn_w[1] * z_org + attn_w[2] * z_per
        return z, attn_w

# ===================== ✅ 多视图 GAT 模型（修复版） =====================
class MultiViewGAT(nn.Module):
    def __init__(self, dim_cf, dim_org, dim_per):
        super().__init__()

        self.gat_cf = GraphAttentionLayer(dim_cf, HIDDEN_DIM, HEADS)
        self.gat_org = GraphAttentionLayer(dim_org, HIDDEN_DIM, HEADS)
        self.gat_per = GraphAttentionLayer(dim_per, HIDDEN_DIM, HEADS)

        self.proj_cf = nn.Linear(HIDDEN_DIM * HEADS, OUT_DIM)
        self.proj_org = nn.Linear(HIDDEN_DIM * HEADS, OUT_DIM)
        self.proj_per = nn.Linear(HIDDEN_DIM * HEADS, OUT_DIM)

        self.view_fusion = ViewAttentionFusion()
        self.dropout = nn.Dropout(DROPOUT)
        self.norm = nn.LayerNorm(OUT_DIM)

    def forward(self, cf, org, per, adj_cf, adj_org, adj_per):

        h_cf = self.dropout(self.gat_cf(cf, adj_cf))
        h_org = self.dropout(self.gat_org(org, adj_org))
        h_per = self.dropout(self.gat_per(per, adj_per))

        z_cf = self.norm(self.proj_cf(h_cf))
        z_org = self.norm(self.proj_org(h_org))
        z_per = self.norm(self.proj_per(h_per))

        z, view_weight = self.view_fusion(z_cf, z_org, z_per)

        z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        return z, view_weight
# ===================== 损失函数（稳定版） =====================
class LossModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.NU = NU
        self.beta_ml = 1.0
        self.beta_cl = 1.0

    def get_q(self, z, centers):
        # Eq. (26): DEC-style soft assignment with Student's t-distribution.
        # No extra temperature sharpening is applied here, so the implementation
        # matches the formula used in the paper.
        dist = torch.sum((z.unsqueeze(1) - centers) ** 2, dim=2)

        q = 1.0 / (1.0 + dist / self.NU)
        q = q ** ((self.NU + 1.0) / 2.0)

        q = q / (torch.sum(q, dim=1, keepdim=True) + 1e-8)
        q = torch.clamp(q, 1e-8, 1.0)
        return q

    def dec_loss(self, z, centers):
        q = self.get_q(z, centers)
        p = q ** 2 / torch.sum(q, dim=0, keepdim=True)
        p = p / (torch.sum(p, dim=1, keepdim=True) + 1e-8)
        p = torch.clamp(p, 1e-8, 1.0)
        l_clu = F.kl_div(torch.log(q), p, reduction="batchmean")
        return l_clu, q

    def recon_loss(self, z, adj_list):
        z_norm = F.normalize(z, p=2, dim=1)
        A_hat = torch.sigmoid(torch.matmul(z_norm, z_norm.t()))
        loss = 0.0
        for adj in adj_list:
            loss += F.mse_loss(A_hat, adj)
        return loss / len(adj_list)

    def entropy_loss(self, q):
        return torch.mean(torch.sum(-q * torch.log(q + 1e-8), dim=1))

    def _same_cluster_prob(self, q, pairs):
        if pairs is None or len(pairs) == 0:
            return q.new_zeros((0,))
        pairs = torch.as_tensor(pairs, dtype=torch.long, device=q.device)
        qi = q[pairs[:, 0]]
        qj = q[pairs[:, 1]]
        same_prob = torch.sum(qi * qj, dim=1)
        return torch.clamp(same_prob, 1e-8, 1.0)

    def constraint_loss(self, q, must_link_pairs=None, cannot_link_pairs=None):
        l_ml = q.new_tensor(0.0)
        l_cl = q.new_tensor(0.0)
        ml_same = q.new_tensor(0.0)
        cl_diff = q.new_tensor(0.0)

        if must_link_pairs is not None and len(must_link_pairs) > 0:
            same_prob = self._same_cluster_prob(q, must_link_pairs)
            l_ml = -torch.mean(torch.log(same_prob))
            ml_same = torch.mean(same_prob)

        if cannot_link_pairs is not None and len(cannot_link_pairs) > 0:
            same_prob = self._same_cluster_prob(q, cannot_link_pairs)
            # Eq. (32): margin-based cannot-link regularization.
            l_cl = torch.mean(torch.relu(same_prob - CONSTRAINT_MARGIN))
            cl_diff = torch.mean(1.0 - same_prob)

        l_con = self.beta_ml * l_ml + self.beta_cl * l_cl
        stats = {
            "l_ml": l_ml.detach(),
            "l_cl": l_cl.detach(),
            "ml_same": ml_same.detach(),
            "cl_diff": cl_diff.detach(),
        }
        return l_con, stats

    def forward(self, z, centers, adj_list, must_link_pairs=None, cannot_link_pairs=None):
        l_clu, q = self.dec_loss(z, centers)
        l_rec = self.recon_loss(z, adj_list)
        l_con, con_stats = self.constraint_loss(q, must_link_pairs, cannot_link_pairs)
        l_ent = self.entropy_loss(q)

        return {
            "l_clu": l_clu,
            "l_rec": l_rec,
            "l_con": l_con,
            "l_ent": l_ent,
            "q": q,
            **con_stats,
        }
# ===================== 数据加载（兼容无超实例版本） =====================
def load_data(dataset_name):
    file_path = f"product/multi_view_graph_{dataset_name}.npz"
    if not os.path.exists(file_path):
        file_path = f"product/multi_view_features_no_hyper_{dataset_name}.npz"

    data = np.load(file_path, allow_pickle=True)

    cf = torch.FloatTensor(data["cf_feat"]).to(DEVICE)
    org = torch.FloatTensor(data["org_feat"]).to(DEVICE)
    per = torch.FloatTensor(data["per_feat"]).to(DEVICE)

    cf = F.normalize(cf, p=2, dim=1)
    org = F.normalize(org, p=2, dim=1)
    per = F.normalize(per, p=2, dim=1)

    adj_cf = torch.FloatTensor(data["adj_cf"]).to(DEVICE)
    adj_org = torch.FloatTensor(data["adj_org"]).to(DEVICE)
    adj_per = torch.FloatTensor(data["adj_per"]).to(DEVICE)

    must_link_pairs = data["must_link_pairs"] if "must_link_pairs" in data.files else np.empty((0, 2), dtype=np.int64)
    cannot_link_pairs = data["cannot_link_pairs"] if "cannot_link_pairs" in data.files else np.empty((0, 2), dtype=np.int64)

    return cf, org, per, adj_cf, adj_org, adj_per, must_link_pairs, cannot_link_pairs
def compute_constraint_satisfaction_rate(cluster_pred, must_link_pairs=None, cannot_link_pairs=None):
    """
    基于真实 must-link / cannot-link 约束计算 CSR
    """
    valid_pairs = 0
    total_pairs = 0

    if must_link_pairs is not None and len(must_link_pairs) > 0:
        for i, j in must_link_pairs:
            total_pairs += 1
            if cluster_pred[i] == cluster_pred[j]:
                valid_pairs += 1

    if cannot_link_pairs is not None and len(cannot_link_pairs) > 0:
        for i, j in cannot_link_pairs:
            total_pairs += 1
            if cluster_pred[i] != cluster_pred[j]:
                valid_pairs += 1

    if total_pairs == 0:
        return 0.0

    return round(valid_pairs / total_pairs, 4)

def compute_must_link_rate(cluster_pred, must_link_pairs=None):
    if must_link_pairs is None or len(must_link_pairs) == 0:
        return 0.0
    correct = 0
    for i, j in must_link_pairs:
        if cluster_pred[i] == cluster_pred[j]:
            correct += 1
    return round(correct / len(must_link_pairs), 4)

def compute_cannot_link_rate(cluster_pred, cannot_link_pairs=None):
    if cannot_link_pairs is None or len(cannot_link_pairs) == 0:
        return 0.0
    correct = 0
    for i, j in cannot_link_pairs:
        if cluster_pred[i] != cluster_pred[j]:
            correct += 1
    return round(correct / len(cannot_link_pairs), 4)

# ===================== 训练（✅ 核心修复：聚类+指标输出） =====================
def train_dataset(dataset_name):
    print(f"\n{'=' * 60}")
    print(f"🚀 train {dataset_name}")
    print(f"{'=' * 60}")

    cf, org, per, adj_cf, adj_org, adj_per, must_link_pairs, cannot_link_pairs = load_data(dataset_name)

    model = MultiViewGAT(
        dim_cf=cf.shape[1],
        dim_org=org.shape[1],
        dim_per=per.shape[1]
    ).to(DEVICE)
    loss_fn = LossModule()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    # ===== Stage A: pretrain encoder with reconstruction only =====
    print("🔹 Stage A: reconstruction pretraining")
    for epoch in range(PRETRAIN_EPOCHS):
        optimizer.zero_grad()
        z, view_w = model(cf, org, per, adj_cf, adj_org, adj_per)
        l_rec = loss_fn.recon_loss(z, [adj_cf, adj_org, adj_per])
        l_rec.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_VALUE)
        optimizer.step()

        if (epoch + 1) % 5 == 0:
            print(f"[Pretrain] Epoch {epoch + 1:2d} | Rec={l_rec:.4f}")

    with torch.no_grad():
        z_init, _ = model(cf, org, per, adj_cf, adj_org, adj_per)
        z_init = z_init.detach().cpu().numpy()
        kmeans = KMeans(CLUSTER_NUM, random_state=42, n_init="auto")
        cluster_pred = kmeans.fit_predict(z_init)
        centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=DEVICE)

    model.train()
    print("🔹 Stage B: joint optimization")
    for epoch in range(EPOCHS):
        optimizer.zero_grad()

        z, view_w = model(cf, org, per, adj_cf, adj_org, adj_per)
        loss_dict = loss_fn(
            z, centers, [adj_cf, adj_org, adj_per],
            must_link_pairs=must_link_pairs,
            cannot_link_pairs=cannot_link_pairs
        )

        gamma2_eff = 0.0
        if epoch >= WARMUP_EPOCHS:
            gamma2_eff = GAMMA2 * min(1.0, (epoch - WARMUP_EPOCHS + 1) / 5.0)

        total_loss = (
                loss_dict["l_clu"]
                + GAMMA1 * loss_dict["l_rec"]
                + gamma2_eff * loss_dict["l_con"]
                + GAMMA3 * loss_dict["l_ent"]
        )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_VALUE)
        optimizer.step()

        # 每 10 轮更新一次 centers
        if (epoch + 1) % KMEANS_UPDATE_EVERY == 0:
            with torch.no_grad():
                z_np = z.detach().cpu().numpy()
                kmeans = KMeans(CLUSTER_NUM, random_state=42, n_init="auto")
                cluster_pred = kmeans.fit_predict(z_np)
                centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=DEVICE)

        if (epoch + 1) % 5 == 0:
            hard_pred = torch.argmax(loss_dict["q"], dim=1).detach().cpu().numpy()

            csr = compute_constraint_satisfaction_rate(
                hard_pred,
                must_link_pairs=must_link_pairs,
                cannot_link_pairs=cannot_link_pairs
            )
            ml_rate = compute_must_link_rate(hard_pred, must_link_pairs)
            cl_rate = compute_cannot_link_rate(hard_pred, cannot_link_pairs)
            q = loss_dict["q"]
            q_entropy = torch.mean(torch.sum(-q * torch.log(q + 1e-8), dim=1)).item()

            print(
                f"Epoch {epoch + 1:2d} | "
                f"Loss={total_loss:.4f} | "
                f"Clu={loss_dict['l_clu']:.4f} | "
                f"Rec={loss_dict['l_rec']:.4f} | "
                f"Con={loss_dict['l_con']:.4f} | "
                f"Ent={loss_dict['l_ent']:.4f} | "
                f"ML={loss_dict['l_ml']:.4f} | "
                f"CL={loss_dict['l_cl']:.4f} | "
                f"ML_same={loss_dict['ml_same']:.4f} | "
                f"CL_diff={loss_dict['cl_diff']:.4f} | "
                f"Q_entropy={q_entropy:.4f} | "
                f"CSR={csr:.4f} | "
                f"ML_rate={ml_rate:.4f} | "
                f"CL_rate={cl_rate:.4f} | "
                f"g2={gamma2_eff:.3f}"
            )
    with torch.no_grad():
        z_final, _ = model(cf, org, per, adj_cf, adj_org, adj_per)
        q_final = loss_fn.get_q(z_final, centers)
        q_pred = torch.argmax(q_final, dim=1).cpu().numpy()

    csr_q = compute_constraint_satisfaction_rate(
        q_pred,
        must_link_pairs=must_link_pairs,
        cannot_link_pairs=cannot_link_pairs
    )
    ml_rate_q = compute_must_link_rate(q_pred, must_link_pairs)
    cl_rate_q = compute_cannot_link_rate(q_pred, cannot_link_pairs)

    model.eval()
    with torch.no_grad():
        embedding, view_w = model(cf, org, per, adj_cf, adj_org, adj_per)
        embedding = F.normalize(embedding, p=2, dim=1)
        embedding = embedding.cpu().numpy()
        if np.var(embedding) < 1e-6:
            embedding += np.random.normal(0, 1e-4, embedding.shape)
        cluster_pred = KMeans(CLUSTER_NUM, random_state=42, n_init="auto").fit_predict(embedding)

    sil = silhouette_score(embedding, cluster_pred)
    ch = calinski_harabasz_score(embedding, cluster_pred)
    db = davies_bouldin_score(embedding, cluster_pred)
    csr = compute_constraint_satisfaction_rate(
        cluster_pred,
        must_link_pairs=must_link_pairs,
        cannot_link_pairs=cannot_link_pairs
    )

    print(f"\nConstraint metrics:")
    print(f"CSR:       {csr:.4f}")

    print(f"\nClustering metrics:")
    print(f"Silhouette: {sil:.4f}")
    print(f"CH:        {ch:.4f}")
    print(f"DB:        {db:.4f}")

    np.savez(
        f"result/cluster_result_{dataset_name}.npz",
        embedding=embedding,
        cluster_pred=cluster_pred,
        silhouette=sil,
        ch=ch,
        db=db,
        csr=csr,
        csr_q=csr_q,
        ml_rate_q=ml_rate_q,
        cl_rate_q=cl_rate_q,
    )

    return embedding, cluster_pred

# ===================== 运行 =====================
if __name__ == "__main__":
    # 重新训练
    for ds in DATASETS:
        train_dataset(ds)
    print("\n🎉 所有训练完成！")