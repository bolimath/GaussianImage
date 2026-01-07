import argparse
import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

SIGMA_EPSILON = 1e-5
MERGE_BATCH = 256
TARGET_CELLS = 512
LPIPS_WEIGHT = 0.2
GUIDED_TV_WEIGHT = 0.1
KL_WEIGHT = 0.01
ERR_WEIGHT = 1.0
COLOR_WEIGHT = 0.5
DIR_WEIGHT = 0.2
SIZE_PENALTY = 0.01
MICRO_STEPS = 30
BASE_SCALE = 1.0


def optional_lpips(device: torch.device):
    try:
        import lpips  # type: ignore

        return lpips.LPIPS(net="alex").to(device)
    except Exception:
        return None


def gaussian_kernel(size: int = 5, sigma: float = 1.0, device: Optional[torch.device] = None):
    coords = torch.arange(size, device=device) - size // 2
    grid_x, grid_y = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(grid_x**2 + grid_y**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    return kernel


def sobel_kernels(device: torch.device):
    kx = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device
    ).unsqueeze(0).unsqueeze(0)
    ky = torch.tensor(
        [[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32, device=device
    ).unsqueeze(0).unsqueeze(0)
    return kx, ky


def compute_structure_tensors(image: torch.Tensor):
    """
    Args:
        image: [1, 3, H, W] tensor in [0,1]
    Returns:
        theta, anisotropy ratio r, J components
    """
    device = image.device
    _, _, H, W = image.shape
    luminance = (
        0.2989 * image[:, 0:1] + 0.5870 * image[:, 1:2] + 0.1140 * image[:, 2:3]
    )
    kx, ky = sobel_kernels(device)
    padding = 1
    grad_x = F.conv2d(luminance, kx, padding=padding)
    grad_y = F.conv2d(luminance, ky, padding=padding)

    g_kernel = gaussian_kernel(size=5, sigma=1.0, device=device).unsqueeze(0).unsqueeze(0)
    J_xx = F.conv2d(grad_x * grad_x, g_kernel, padding=2)
    J_yy = F.conv2d(grad_y * grad_y, g_kernel, padding=2)
    J_xy = F.conv2d(grad_x * grad_y, g_kernel, padding=2)

    trace = J_xx + J_yy
    det = J_xx * J_yy - J_xy * J_xy
    sqrt_term = torch.sqrt(torch.clamp(trace * trace - 4 * det, min=0.0))
    lambda1 = 0.5 * (trace + sqrt_term)
    lambda2 = 0.5 * (trace - sqrt_term)

    theta = 0.5 * torch.atan2(2 * J_xy, (J_xx - J_yy).clamp(min=1e-12))
    r = torch.sqrt(torch.clamp(lambda1, min=SIGMA_EPSILON) / torch.clamp(lambda2, min=SIGMA_EPSILON))

    return theta.squeeze(0), r.squeeze(0), (J_xx.squeeze(0), J_yy.squeeze(0), J_xy.squeeze(0)), luminance


@dataclass
class Region:
    id: int
    pixels: torch.Tensor  # [n_pix] flattened indices
    mu: torch.Tensor  # [2]
    sigma: torch.Tensor  # [2,2]
    color: torch.Tensor  # [3]
    alpha: float
    weight_sum: float
    moment_sum: torch.Tensor  # [2,2]
    color_sum: torch.Tensor  # [3]
    mu_sum: torch.Tensor  # [2]
    principal_dir: torch.Tensor  # [2]
    version: int = 0

    @property
    def size(self) -> int:
        return int(self.pixels.numel())


def ensure_pos_def(sigma: torch.Tensor) -> torch.Tensor:
    eigvals, eigvecs = torch.linalg.eigh(sigma)
    eigvals = torch.clamp(eigvals, min=SIGMA_EPSILON)
    return eigvecs @ torch.diag(eigvals) @ eigvecs.transpose(0, 1)


def initialize_regions(image: torch.Tensor, base_scale: float = BASE_SCALE) -> Tuple[Dict[int, Region], Dict[int, set]]:
    """
    Args:
        image: [1,3,H,W] tensor in [0,1]
    Returns:
        regions dict and adjacency dict
    """
    _, _, H, W = image.shape
    device = image.device
    theta, r, _, _ = compute_structure_tensors(image)

    ys, xs = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    coords = torch.stack([xs, ys], dim=-1).float()  # [H,W,2]
    s1 = base_scale * torch.sqrt(r)
    s2 = base_scale / torch.sqrt(r)

    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    R = torch.stack(
        [
            torch.stack([cos_t, -sin_t], dim=-1),
            torch.stack([sin_t, cos_t], dim=-1),
        ],
        dim=-2,
    )  # [H,W,2,2]
    D = torch.zeros((H, W, 2, 2), device=device)
    D[..., 0, 0] = s2 * s2
    D[..., 1, 1] = s1 * s1
    Sigma = R @ D @ R.transpose(-1, -2)
    Sigma = Sigma.view(-1, 2, 2)
    det = torch.linalg.det(Sigma).clamp(min=SIGMA_EPSILON)
    alpha = torch.sqrt(det)

    colors = image.permute(0, 2, 3, 1).reshape(-1, 3)
    coords_flat = coords.view(-1, 2)
    theta_flat = theta.reshape(-1)
    alpha_flat = alpha

    regions: Dict[int, Region] = {}
    adjacency: Dict[int, set] = {}
    idx = 0
    for y in range(H):
        for x in range(W):
            flat_idx = y * W + x
            mu = coords_flat[flat_idx]
            sigma = Sigma[flat_idx]
            color = colors[flat_idx]
            a = float(alpha_flat[flat_idx].item())
            w = a
            sigma_pd = ensure_pos_def(sigma)
            eigvals, eigvecs = torch.linalg.eigh(sigma_pd)
            principal = eigvecs[:, torch.argmax(eigvals)]
            region = Region(
                id=idx,
                pixels=torch.tensor([flat_idx], device=device, dtype=torch.long),
                mu=mu,
                sigma=sigma_pd,
                color=color,
                alpha=a,
                weight_sum=w,
                moment_sum=w * (sigma_pd + torch.outer(mu, mu)),
                color_sum=w * color,
                mu_sum=w * mu,
                principal_dir=principal,
            )
            regions[idx] = region
            adjacency[idx] = set()
            idx += 1
    # build adjacency (4-neighbor)
    for y in range(H):
        for x in range(W):
            node = y * W + x
            if x + 1 < W:
                adjacency[node].add(node + 1)
            if y + 1 < H:
                adjacency[node].add(node + W)
            if x - 1 >= 0:
                adjacency[node].add(node - 1)
            if y - 1 >= 0:
                adjacency[node].add(node - W)
    return regions, adjacency


def region_stats_from_sums(color_sum: torch.Tensor, mu_sum: torch.Tensor, moment_sum: torch.Tensor, weight_sum: float):
    color = color_sum / weight_sum
    mu = mu_sum / weight_sum
    sigma = moment_sum / weight_sum - torch.outer(mu, mu)
    sigma = ensure_pos_def(sigma)
    eigvals, eigvecs = torch.linalg.eigh(sigma)
    principal = eigvecs[:, torch.argmax(eigvals)]
    alpha = math.sqrt(max(torch.linalg.det(sigma).item(), SIGMA_EPSILON))
    return mu, sigma, color, alpha, principal


def merge_regions(region_a: Region, region_b: Region, new_id: int) -> Region:
    weight_sum = region_a.weight_sum + region_b.weight_sum
    color_sum = region_a.color_sum + region_b.color_sum
    mu_sum = region_a.mu_sum + region_b.mu_sum
    moment_sum = region_a.moment_sum + region_b.moment_sum
    mu, sigma, color, alpha, principal = region_stats_from_sums(color_sum, mu_sum, moment_sum, weight_sum)
    pixels = torch.cat([region_a.pixels, region_b.pixels])
    return Region(
        id=new_id,
        pixels=pixels,
        mu=mu,
        sigma=sigma,
        color=color,
        alpha=alpha,
        weight_sum=float(weight_sum),
        moment_sum=moment_sum,
        color_sum=color_sum,
        mu_sum=mu_sum,
        principal_dir=principal,
    )


def region_angle(region: Region) -> float:
    vec = region.principal_dir
    return float(torch.atan2(vec[1], vec[0]).item())


def merge_cost(region_a: Region, region_b: Region, H: int, W: int) -> float:
    color_diff = torch.mean((region_a.color - region_b.color) ** 2).item()
    angle_diff = abs(region_angle(region_a) - region_angle(region_b))
    angle_diff = min(angle_diff, 2 * math.pi - angle_diff)
    size_term = math.sqrt(region_a.size + region_b.size)
    err_proxy = color_diff * (region_a.size + region_b.size) / (H * W)
    cost = (
        ERR_WEIGHT * err_proxy
        + COLOR_WEIGHT * color_diff
        + DIR_WEIGHT * angle_diff
        + SIZE_PENALTY * size_term
    )
    return cost


def build_heap(regions: Dict[int, Region], adjacency: Dict[int, set], H: int, W: int):
    heap = []
    counter = 0
    for a, neighbors in adjacency.items():
        for b in neighbors:
            if a < b:
                cost = merge_cost(regions[a], regions[b], H, W)
                heapq.heappush(heap, (cost, counter, a, b, regions[a].version, regions[b].version))
                counter += 1
    return heap, counter


def render_image(
    regions: Iterable[Region],
    H: int,
    W: int,
    device: torch.device,
    return_alpha: bool = False,
):
    color_accum = torch.zeros(3, H, W, device=device)
    weight_sum_map = torch.zeros(H, W, device=device)
    for region in regions:
        sigma = region.sigma + SIGMA_EPSILON * torch.eye(2, device=device)
        det = torch.det(sigma).clamp(min=SIGMA_EPSILON)
        inv = torch.inverse(sigma)

        eigvals = torch.linalg.eigvalsh(sigma)
        std_max = torch.sqrt(torch.max(eigvals))
        radius = max(1.0, 3.0 * std_max.item())
        x0 = max(int(region.mu[0] - radius), 0)
        x1 = min(int(region.mu[0] + radius) + 1, W)
        y0 = max(int(region.mu[1] - radius), 0)
        y1 = min(int(region.mu[1] + radius) + 1, H)
        if x0 >= x1 or y0 >= y1:
            continue
        xs = torch.arange(x0, x1, device=device)
        ys = torch.arange(y0, y1, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([grid_x, grid_y], dim=-1).float()
        diff = coords - region.mu
        diff_vec = diff.view(-1, 2)
        mahal = torch.sum((diff_vec @ inv) * diff_vec, dim=-1)
        weights = region.alpha * torch.exp(-0.5 * mahal) / (2 * math.pi * math.sqrt(det.item()))
        weights = weights.view(y1 - y0, x1 - x0)
        weight_sum_map[y0:y1, x0:x1] += weights
        color = region.color.view(3, 1, 1)
        color_accum[:, y0:y1, x0:x1] += color * weights
    image = color_accum / (weight_sum_map + 1e-9)
    if return_alpha:
        alpha_map = weight_sum_map / (weight_sum_map + 1e-9)
        return image, alpha_map, weight_sum_map
    return image


def kl_divergence_gaussian(mu_p: torch.Tensor, sigma_p: torch.Tensor, mu_q: torch.Tensor, sigma_q: torch.Tensor):
    d = mu_p.shape[-1]
    inv_sigma_q = torch.inverse(sigma_q)
    trace_term = torch.trace(inv_sigma_q @ sigma_p)
    diff = (mu_q - mu_p).unsqueeze(-1)
    mahal = (diff.transpose(0, 1) @ inv_sigma_q @ diff).squeeze()
    log_det_ratio = torch.log(torch.det(sigma_q) / torch.det(sigma_p + SIGMA_EPSILON * torch.eye(d, device=mu_p.device) ))
    return 0.5 * (log_det_ratio - d + trace_term + mahal)


def compute_color_stats(pixels: torch.Tensor, base_colors: torch.Tensor):
    """
    pixels: [N] indices
    base_colors: [P,3]
    """
    colors = base_colors[pixels]
    if colors.shape[0] < 2:
        mean = colors.mean(dim=0)
        cov = torch.eye(3, device=colors.device) * 1e-3
        return mean, cov
    mean = colors.mean(dim=0)
    centered = colors - mean
    cov = (centered.t() @ centered) / colors.shape[0]
    cov = cov + 1e-5 * torch.eye(3, device=colors.device)
    return mean, cov


def guided_tv_loss(alpha_render: torch.Tensor, target_lum: torch.Tensor):
    device = alpha_render.device
    kx, ky = sobel_kernels(device)
    grad_alpha_x = F.conv2d(alpha_render.unsqueeze(0).unsqueeze(0), kx, padding=1)
    grad_alpha_y = F.conv2d(alpha_render.unsqueeze(0).unsqueeze(0), ky, padding=1)
    grad_target_x = F.conv2d(target_lum.unsqueeze(0).unsqueeze(0), kx, padding=1)
    grad_target_y = F.conv2d(target_lum.unsqueeze(0).unsqueeze(0), ky, padding=1)
    loss_x = F.mse_loss(grad_alpha_x, grad_target_x)
    loss_y = F.mse_loss(grad_alpha_y, grad_target_y)
    return loss_x + loss_y


def micro_tune(
    regions: Dict[int, Region],
    base_image: torch.Tensor,
    base_luminance: torch.Tensor,
    device: torch.device,
    lpips_model=None,
):
    active_regions = list(regions.values())
    if not active_regions:
        return regions
    colors = torch.stack([r.color for r in active_regions], dim=0).to(device)
    mus = torch.stack([r.mu for r in active_regions], dim=0).to(device)
    sigmas = torch.stack([r.sigma for r in active_regions], dim=0).to(device)
    alphas = torch.tensor([r.alpha for r in active_regions], device=device).unsqueeze(-1)
    weight_sums = torch.tensor([r.weight_sum for r in active_regions], device=device)

    chol = torch.linalg.cholesky(sigmas + SIGMA_EPSILON * torch.eye(2, device=device))
    L_raw = torch.stack(
        [torch.log(chol[:, 0, 0]), chol[:, 1, 0], torch.log(chol[:, 1, 1])],
        dim=-1,
    )
    alpha_raw = torch.logit(torch.clamp(alphas / (1 + alphas), min=1e-4, max=1 - 1e-4))

    mus_param = nn.Parameter(mus)
    L_param = nn.Parameter(L_raw)
    color_param = nn.Parameter(colors)
    alpha_param = nn.Parameter(alpha_raw)
    opt = torch.optim.AdamW([mus_param, L_param, color_param, alpha_param], lr=5e-3)
    base_colors = base_image.permute(0, 2, 3, 1).reshape(-1, 3)

    for _ in range(MICRO_STEPS):
        opt.zero_grad()
        L = torch.stack(
            [
                torch.stack([torch.exp(L_param[:, 0]), torch.zeros_like(L_param[:, 0])], dim=-1),
                torch.stack([L_param[:, 1], torch.exp(L_param[:, 2])], dim=-1),
            ],
            dim=-2,
        )
        sigma_opt = L @ L.transpose(-1, -2) + SIGMA_EPSILON * torch.eye(2, device=device)
        alpha_opt = torch.sigmoid(alpha_param)
        tuned_regions = []
        for i in range(len(active_regions)):
            tuned_regions.append(
                Region(
                    id=active_regions[i].id,
                    pixels=active_regions[i].pixels,
                    mu=mus_param[i],
                    sigma=sigma_opt[i],
                    color=torch.sigmoid(color_param[i]),
                    alpha=float(alpha_opt[i].item()),
                    weight_sum=float(weight_sums[i].item()),
                    moment_sum=weight_sums[i] * (sigma_opt[i] + torch.outer(mus_param[i], mus_param[i])),
                    color_sum=weight_sums[i] * torch.sigmoid(color_param[i]),
                    mu_sum=weight_sums[i] * mus_param[i],
                    principal_dir=active_regions[i].principal_dir,
                )
            )
        rendered, alpha_map, _ = render_image(tuned_regions, base_image.shape[2], base_image.shape[3], device, return_alpha=True)
        l1_loss = F.l1_loss(rendered.unsqueeze(0), base_image)
        if lpips_model is not None:
            lpips_in = (rendered.unsqueeze(0) * 2 - 1).clamp(-1, 1)
            lpips_target = (base_image * 2 - 1).clamp(-1, 1)
            lpips_loss = lpips_model(lpips_in, lpips_target).mean()
        else:
            lpips_loss = torch.tensor(0.0, device=device)
        fidelity = (1 - LPIPS_WEIGHT) * l1_loss + LPIPS_WEIGHT * lpips_loss
        gtv = guided_tv_loss(alpha_map, base_luminance.squeeze(0))

        kl_losses = []
        for i, region in enumerate(tuned_regions):
            mu_c, cov_c = compute_color_stats(region.pixels, base_colors)
            cov_prior = torch.eye(3, device=device) * 1e-5
            kl = kl_divergence_gaussian(
                torch.sigmoid(color_param[i]),
                cov_prior,
                mu_c,
                cov_c,
            )
            kl_losses.append(kl)
        kl_loss = torch.mean(torch.stack(kl_losses)) if kl_losses else torch.tensor(0.0, device=device)
        loss = fidelity + GUIDED_TV_WEIGHT * gtv + KL_WEIGHT * kl_loss
        loss.backward()
        opt.step()

    # write back
    for i, region in enumerate(active_regions):
        L = torch.tensor(
            [
                [math.exp(L_param[i, 0].item()), 0.0],
                [L_param[i, 1].item(), math.exp(L_param[i, 2].item())],
            ],
            device=device,
        )
        sigma = L @ L.t() + SIGMA_EPSILON * torch.eye(2, device=device)
        color = torch.sigmoid(color_param[i]).detach()
        alpha = float(torch.sigmoid(alpha_param[i]).item())
        eigvals, eigvecs = torch.linalg.eigh(sigma)
        principal = eigvecs[:, torch.argmax(eigvals)]
        region.mu = mus_param[i].detach()
        region.sigma = sigma.detach()
        region.color = color.detach()
        region.alpha = alpha
        region.principal_dir = principal.detach()
        region.weight_sum = float(weight_sums[i].item())
        region.color_sum = weight_sums[i] * color
        region.mu_sum = weight_sums[i] * region.mu
        region.moment_sum = weight_sums[i] * (sigma + torch.outer(region.mu, region.mu))
        region.version += 1

    return {r.id: r for r in active_regions}


class SparseGaussianImage:
    def __init__(
        self,
        image_path: str,
        target_cells: int = TARGET_CELLS,
        device: Optional[str] = None,
    ):
        self.image_path = image_path
        self.target_cells = target_cells
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image = self._load_image().to(self.device)
        self.lpips_model = optional_lpips(self.device)

    def _load_image(self):
        img = Image.open(self.image_path).convert("RGB")
        tensor = torch.from_numpy(np.array(img)).float() / 255.0
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        return tensor

    def run(self):
        base_lum = (
            0.2989 * self.image[:, 0:1] + 0.5870 * self.image[:, 1:2] + 0.1140 * self.image[:, 2:3]
        )
        regions, adjacency = initialize_regions(self.image)
        H, W = self.image.shape[2], self.image.shape[3]
        heap, counter = build_heap(regions, adjacency, H, W)
        active_ids = set(regions.keys())
        next_id = max(active_ids) + 1
        merges_since_tune = 0

        while len(active_ids) > self.target_cells and heap:
            cost, _, a, b, ver_a, ver_b = heapq.heappop(heap)
            if a not in active_ids or b not in active_ids:
                continue
            if regions[a].version != ver_a or regions[b].version != ver_b:
                continue
            new_region = merge_regions(regions[a], regions[b], next_id)
            next_id += 1
            active_ids.remove(a)
            active_ids.remove(b)
            del regions[a]
            del regions[b]
            neighbors = (adjacency.get(a, set()) | adjacency.get(b, set())) - {a, b}
            adjacency[new_region.id] = set()
            for n in neighbors:
                if n in active_ids:
                    adjacency[n].discard(a)
                    adjacency[n].discard(b)
                    adjacency[n].add(new_region.id)
                    adjacency[new_region.id].add(n)
                    cost_new = merge_cost(new_region, regions[n], H, W)
                    heapq.heappush(heap, (cost_new, counter, new_region.id, n, new_region.version, regions[n].version))
                    counter += 1
            regions[new_region.id] = new_region
            active_ids.add(new_region.id)
            merges_since_tune += 1
            if merges_since_tune >= MERGE_BATCH or len(active_ids) <= self.target_cells:
                regions = micro_tune(regions, self.image, base_lum, self.device, self.lpips_model)
                merges_since_tune = 0
        # final tune
        regions = micro_tune(regions, self.image, base_lum, self.device, self.lpips_model)
        rendered = render_image(regions.values(), H, W, self.device)
        return rendered, regions


def save_image(tensor: torch.Tensor, path: str):
    tensor = tensor.clamp(0, 1)
    img = tensor.mul(255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    Image.fromarray(img).save(path)


def parse_args():
    parser = argparse.ArgumentParser(description="Sparse Gaussian Image Reconstruction")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--target_cells", type=int, default=TARGET_CELLS, help="Target number of regions")
    parser.add_argument("--device", type=str, default=None, help="Device to run on")
    parser.add_argument("--output", type=str, default="gaussian_reconstruction.png", help="Output path")
    return parser.parse_args()


def main():
    args = parse_args()
    pipeline = SparseGaussianImage(args.image, target_cells=args.target_cells, device=args.device)
    rendered, _ = pipeline.run()
    save_image(rendered, args.output)
    print(f"Saved reconstruction to {args.output}")


if __name__ == "__main__":
    main()
