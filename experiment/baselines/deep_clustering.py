"""DEC and an explicit PyTorch port of the supplied MTC GCN architecture."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import os
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def choose_device(value="auto"):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


@dataclass(frozen=True)
class DECConfig:
    hidden_dims: tuple = (500, 500, 2000)
    latent_dim: int = 10
    pretrain_epochs: int = 50
    epochs: int = 100
    batch_size: int = 256
    learning_rate: float = .001
    target_update_interval: int = 1
    tolerance: float = .001
    min_epochs: int = 10
    n_init: int = 10
    alpha: float = 1.0


def linear_stack(widths, *, final_activation=False):
    layers = []
    for index, (left, right) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(left, right))
        if index < len(widths) - 2 or final_activation:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class DECNetwork(nn.Module):
    def __init__(self, input_dim, k, config):
        super().__init__()
        self.alpha = config.alpha
        self.encoder = linear_stack([input_dim, *config.hidden_dims, config.latent_dim])
        self.decoder = linear_stack([config.latent_dim, *reversed(config.hidden_dims), input_dim])
        self.centers = nn.Parameter(torch.empty(k, config.latent_dim))
        nn.init.xavier_uniform_(self.centers)

    def assign(self, z):
        distance = ((z[:, None, :] - self.centers[None, :, :])**2).sum(dim=2)
        q = (1 + distance / self.alpha).pow(-(self.alpha + 1) / 2)
        return q / q.sum(dim=1, keepdim=True).clamp_min(1e-12)


def dec_target(q):
    weight = q.square() / q.sum(dim=0, keepdim=True).clamp_min(1e-12)
    return weight / weight.sum(dim=1, keepdim=True).clamp_min(1e-12)


def fit_dec(X, k, *, seed, config=DECConfig(), device="auto", progress=None):
    set_seed(seed)
    if config.pretrain_epochs < 1 or config.epochs < 1 or config.target_update_interval < 1:
        raise ValueError("DEC requires positive pretraining/refinement epochs and target interval")
    device = choose_device(device)
    X = torch.as_tensor(np.asarray(X, dtype=np.float32))
    model = DECNetwork(X.shape[1], k, config).to(device)
    history = []
    def record(row):
        history.append(row)
        if progress is not None:
            progress(row)
    optimizer = torch.optim.Adam([*model.encoder.parameters(), *model.decoder.parameters()], lr=config.learning_rate)
    n, batch = len(X), min(config.batch_size, len(X))

    def encode():
        model.eval()
        with torch.no_grad():
            return torch.cat([model.encoder(X[start:start + batch].to(device)).cpu() for start in range(0, n, batch)])

    for epoch in range(config.pretrain_epochs):
        model.train()
        total = 0.0
        for indices in torch.randperm(n).split(batch):
            values = X[indices].to(device)
            loss = F.mse_loss(model.decoder(model.encoder(values)), values)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite DEC autoencoder loss")
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item() * len(indices)
        record({"stage": "ae_pretrain", "epoch": epoch + 1, "loss": total / n})
    embedding = encode()
    initial = KMeans(k, random_state=seed, n_init=config.n_init).fit(embedding.numpy())
    with torch.no_grad():
        model.centers.copy_(torch.as_tensor(initial.cluster_centers_, device=device))
    # Original DEC refinement: encoder and cluster centers only, global P, KL only.
    for parameter in model.decoder.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam([*model.encoder.parameters(), model.centers], lr=config.learning_rate)
    previous = initial.labels_.copy()
    converged = False
    for epoch in range(config.epochs):
        if epoch % config.target_update_interval == 0:
            embedding = encode()
            with torch.no_grad():
                q = model.assign(embedding.to(device)).cpu()
                target = dec_target(q).detach()
                current = q.argmax(dim=1).numpy()
            changed = float(np.mean(current != previous))
            previous = current.copy()
            if epoch >= config.min_epochs and changed < config.tolerance:
                converged = True
                break
        model.train()
        total = 0.0
        for indices in torch.randperm(n).split(batch):
            q_batch = model.assign(model.encoder(X[indices].to(device)))
            loss = F.kl_div(q_batch.clamp_min(1e-12).log(), target[indices].to(device), reduction="batchmean")
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite DEC KL loss")
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item() * len(indices)
        record({"stage": "dec_refinement", "epoch": epoch + 1, "loss": total / n,
                        "target_changed_fraction": changed, "reconstruction_weight": 0.0})
    embedding = encode()
    with torch.no_grad():
        q = model.assign(embedding.to(device)).cpu().numpy()
    labels = q.argmax(axis=1)
    return labels, {"embedding": embedding.numpy(), "soft_assignments": q,
        "cluster_centers": model.centers.detach().cpu().numpy(), "history": history,
        "converged": converged, "final_assignment": "DEC_Student_t_argmax",
        "last_target_distribution": target.numpy(), "decoder_frozen_in_refinement": True, "config": asdict(config),
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()}}


class MTCBudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class MTCConfig:
    knn: int = 3
    hidden_dims_view: tuple = (64, 64)
    hidden_dims_fused: tuple = (64, 64)
    pretrain_epochs: int = 2000
    epochs: int = 400
    graph_pretrain_lr: float = .0001
    graph_joint_lr: float = .01
    encoder_lr: float = .0001
    lambda_trace: float = .001
    memory_gib: float = 16.0
    n_init: int = 10
    spectral_mode: str = "source_detached"


def mtc_memory_estimate(n, widths):
    # Native N-by-N trainable matrices are deliberately retained, not replaced
    # with low-rank factors. 48 includes optimizer, gradients and dense temporaries.
    return {"four_parameter_matrices_bytes": 4 * n * n * 4,
            "parameter_gradient_adam_lower_bound_bytes": 16 * n * n * 4,
            "conservative_peak_bytes": int(4 * (48 * n * n + 12 * n * (sum(widths) + 128)))}


def check_mtc_budget(n, widths, config):
    estimate = mtc_memory_estimate(n, widths)
    if estimate["conservative_peak_bytes"] > config.memory_gib * 1024**3:
        raise MTCBudgetExceeded(f"Native MTC N={n}: estimated dense peak={estimate['conservative_peak_bytes']/1024**3:.2f} GiB; "
                               f"configured budget={config.memory_gib:.2f} GiB. No automatic subsampling is permitted.")
    return estimate


def knn_adjacency(X, k):
    n = X.shape[0]
    if n < 2 or k < 1:
        raise ValueError("MTC requires at least two cases and positive k")
    k = min(k, n - 1)
    indices = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=1).fit(X).kneighbors(X, return_distance=False)
    adjacency = np.zeros((n, n), dtype=np.float32)
    for row, neighbors in enumerate(indices):
        chosen = [index for index in neighbors if index != row][:k]
        adjacency[row, chosen] = 1
    return np.maximum(adjacency, adjacency.T)


def normalize_gcn(adjacency, *, self_loops=False):
    if self_loops:
        adjacency = adjacency + torch.eye(len(adjacency), device=adjacency.device)
    degree = adjacency.sum(dim=1)
    inverse = degree.clamp_min(1).rsqrt()
    return inverse[:, None] * adjacency * inverse[None, :]


class GraphConvolution(nn.Module):
    """DGL GraphConv(norm='both') on an undirected dense graph, without DGL ABI dependencies."""
    def __init__(self, left, right):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(left, right))
        self.bias = nn.Parameter(torch.zeros(right))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, adjacency, x):
        return adjacency @ (x @ self.weight) + self.bias


class MTCGraphEmbedding(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(torch.randn(n, n)) for _ in range(3)])
        self.fc = nn.Linear(n, n)

    def forward(self, adjacency):
        return self.fc(sum(matrix @ weight for matrix, weight in zip(adjacency, self.weights)))


class MTCNetwork(nn.Module):
    def __init__(self, widths, config):
        super().__init__()
        a, b = config.hidden_dims_view
        c, d = config.hidden_dims_fused
        self.views = nn.ModuleList([nn.ModuleList([GraphConvolution(width, a), GraphConvolution(a, b)]) for width in widths])
        self.fusion_weights = nn.ParameterList([nn.Parameter(torch.randn(b, b)) for _ in range(3)])
        self.fusion_linear = nn.Linear(b, b)
        self.fused = nn.ModuleList([GraphConvolution(b, c), GraphConvolution(c, d)])
        self.decoder_weight = nn.Parameter(torch.empty(d, d))
        nn.init.xavier_uniform_(self.decoder_weight)

    def forward(self, adjacency, features, consensus):
        values = []
        for graph, x, layers in zip(adjacency, features, self.views):
            values.append(layers[1](graph, F.relu(layers[0](graph, x))))
        z = self.fusion_linear(sum(x @ weight for x, weight in zip(values, self.fusion_weights)))
        z = self.fused[1](consensus, F.relu(self.fused[0](consensus, z)))
        # BCEWithLogitsLoss expects logits; the supplied zip applied sigmoid twice.
        return (z @ self.decoder_weight) @ z.T, z


def consensus_graph(raw):
    binary = torch.round(raw.detach().clamp(0, 1) + .1)
    return ((binary + binary.T) > 0).to(raw.dtype)


def spectral_trace(raw, k, mode):
    # Documented correction to the zip: use a symmetric graph for a real
    # eigenspace, and retain gradients through the soft adjacency in trace(Q'AQ).
    soft = (raw.clamp(0, 1) + raw.T.clamp(0, 1)) / 2
    binary = soft.detach().round()
    with torch.no_grad():
        laplacian = torch.diag(binary.sum(dim=1)) - binary
        _, vectors = torch.linalg.eigh(laplacian)
        q = vectors[:, :k]
    if mode == "soft_adjacency":
        used = soft
    elif mode == "source_detached":
        used = soft.round()  # Explicit audit mode reproduces zero round gradients.
    else:
        raise ValueError("Unknown MTC spectral mode")
    return torch.trace(q.T @ used @ q).square()


def fit_mtc(views, k, *, seed, config=MTCConfig(), device="auto", progress=None):
    n = views[0].shape[0]
    if len(views) != 3 or any(view.shape[0] != n or view.shape[1] < 1 for view in views):
        raise ValueError("MTC needs three nonempty aligned native trace views")
    estimate = check_mtc_budget(n, [view.shape[1] for view in views], config)
    if config.pretrain_epochs < 1 or config.epochs < 1 or not 1 < k < n:
        raise ValueError("Invalid MTC training schedule or target K")
    set_seed(seed)
    device = choose_device(device)
    features = [torch.as_tensor(view.toarray() if hasattr(view, "toarray") else view,
                                dtype=torch.float32, device=device) for view in views]
    raw_adjacency = [torch.as_tensor(knn_adjacency(view, config.knn), device=device) for view in views]
    normalized = [normalize_gcn(adjacency) for adjacency in raw_adjacency]
    graph_model = MTCGraphEmbedding(n).to(device)
    model = MTCNetwork([view.shape[1] for view in views], config).to(device)
    graph_pretrain = torch.optim.Adam(graph_model.parameters(), lr=config.graph_pretrain_lr)
    graph_joint = torch.optim.Adam(graph_model.parameters(), lr=config.graph_joint_lr)
    encoder_pretrain = torch.optim.Adam(model.parameters(), lr=config.encoder_lr)
    encoder_joint = torch.optim.Adam(model.parameters(), lr=config.encoder_lr)
    history = []
    def record(row):
        history.append(row)
        if progress is not None:
            progress(row)
    def graph_reconstruction(raw):
        return sum(F.mse_loss(raw, adjacency) for adjacency in raw_adjacency) / 3
    positive = sum(float(adjacency.sum().item()) for adjacency in raw_adjacency)
    pos_weight = torch.tensor([(3 * n * n - positive) / positive], device=device)
    def reconstruction(logits):
        return sum(F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight) for target in raw_adjacency) / 3
    def update(loss, optimizer):
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite MTC loss")
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    for epoch in range(config.pretrain_epochs):
        loss = graph_reconstruction(graph_model(raw_adjacency))
        update(loss, graph_pretrain)
        record({"stage": "graph_pretrain", "epoch": epoch + 1, "loss": loss.item()})
    consensus = normalize_gcn(consensus_graph(graph_model(raw_adjacency)), self_loops=True)
    for epoch in range(config.pretrain_epochs):
        logits, _ = model(normalized, features, consensus)
        loss = reconstruction(logits)
        update(loss, encoder_pretrain)
        record({"stage": "gae_pretrain", "epoch": epoch + 1, "loss": loss.item()})
    for epoch in range(config.epochs):
        raw = graph_model(raw_adjacency)
        rec = graph_reconstruction(raw)
        spectral = spectral_trace(raw, k, config.spectral_mode)
        loss = rec + config.lambda_trace * spectral
        update(loss, graph_joint)
        consensus = normalize_gcn(consensus_graph(graph_model(raw_adjacency)), self_loops=True)
        logits, _ = model(normalized, features, consensus)
        encoder_loss = reconstruction(logits)
        update(encoder_loss, encoder_joint)
        record({"stage": "joint", "epoch": epoch + 1, "graph_reconstruction": rec.item(),
                        "trace_loss": spectral.item(), "graph_loss": loss.item(), "gae_loss": encoder_loss.item()})
    model.eval()
    with torch.no_grad():
        consensus = normalize_gcn(consensus_graph(graph_model(raw_adjacency)), self_loops=True)
        _, z = model(normalized, features, consensus)
        embedding = z.cpu().numpy()
    labels = KMeans(k, random_state=seed, n_init=config.n_init).fit_predict(embedding)
    return labels, {"embedding": embedding, "history": history, "config": asdict(config),
        "memory_estimate": estimate, "backend": "PyTorch_dense_GraphConv_both_equivalent",
        "implementation_fixes": ["decoder_logits_for_BCEWithLogitsLoss", "device_portability", "three_view_positive_weight",
            "symmetric_spectral_operator", f"spectral_gradient_{config.spectral_mode}"],
        "state_dict": {"graph": {key: value.detach().cpu() for key, value in graph_model.state_dict().items()},
                       "encoder": {key: value.detach().cpu() for key, value in model.state_dict().items()}}}
