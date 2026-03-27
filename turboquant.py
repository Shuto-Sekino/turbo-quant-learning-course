"""
TurboQuant: arXiv:2504.19874 (ICLR 2026) に基づく NumPy 実装
==============================================================

アルゴリズム概要
--------------
Stage 1 — TurboQuantMSE (MSE最適量子化):
  1. γ = ||x||₂  → ノルムを保存 (唯一の定数。量子化定数ではない)
  2. x̂ = x / γ  → 単位球面に正規化
                   各座標が解析的に既知の Beta 分布に従う (データ非依存)
  3. x̂_rot = x̂ @ R.T  → ランダム直交回転 (Hadamard/QR)
                          回転後も座標分布は変わらず Beta 分布のまま
  4. codes = LloydMax(x̂_rot)  → Beta 分布向け Lloyd-Max スカラー量子化
                                  各座標独立に適用 (高次元での近独立性を利用)

  復元: x̂_rot ≈ centroids[codes]
        x_mse ≈ γ · (centroids[codes] @ R)

Stage 2 — QJL 残差補正 (不偏内積推定):
  5. e = x - x_mse  → 量子化残差 (原空間)
  6. ||e|| を保存
  7. signs = sign(S @ e)  → (m,d) ランダムガウス行列で投影し符号を 1bit 保存

不偏内積推定式 (論文 Theorem 3.1):
  E[sign(<S_i, e>) · <S_i, q>] = √(2/π) · <e, q> / ||e||   (S_i ~ N(0, I_d))
  → <e, q> ≈ √(π/2) · ||e|| / m · sign(S·e)^T (S·q)

  全体: <q, k> ≈ <q, k_mse> + √(π/2) · ||e_k|| / m · signs_k^T (S·q)

Beta 分布の密度 (単位球面上の座標の周辺分布):
  f(t) = Γ(d/2) / (√π · Γ((d−1)/2)) · (1−t²)^((d−3)/2),  t ∈ [−1, 1]

理論的圧縮率 (b bits):
  保存情報: b bits/coord + 1 bit/coord(QJL) + 1 scalar(norm) + 1 scalar(residual norm)
  原空間:   32 bits/coord
  → 理論圧縮率 ≈ 32 / (b + 1)  (例: 4-bit → 6.4x, 3-bit → 8x)

参考文献:
  - TurboQuant: arXiv:2504.19874
  - PolarQuant:  arXiv:2502.02617
  - QJL:         arXiv:2401.01011
"""

from __future__ import annotations

import numpy as np


# ============================================================
# Lloyd-Max コードブック
# ============================================================

def compute_lloyd_max_codebook(
    bits: int,
    d: int,
    n_samples: int = 600_000,
    n_iter: int = 150,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    d 次元球面上の座標の周辺分布 (Beta-like) に対する
    Lloyd-Max 最適スカラー量子化コードブックを Monte Carlo で計算する。

    分布: f(t) = C_d · (1−t²)^((d−3)/2), t ∈ [−1, 1]
    サンプリング: x ~ N(0, I_d) を単位球面に正規化して第 1 座標を取る
    (全座標は等価なので第 1 座標で代表できる)

    Args:
        bits:      量子化ビット数
        d:         ベクトルの次元数 (分布の形を決める)
        n_samples: Monte Carlo サンプル数
        n_iter:    Lloyd-Max イテレーション数
        seed:      乱数シード

    Returns:
        centroids:  (2^bits,) float32  各量子化レベルの代表値
        boundaries: (2^bits+1,) float32  区間境界
    """
    levels = 2 ** bits
    rng = np.random.default_rng(seed)

    # Beta-like 分布からのサンプリング
    # N(0, I_d) を正規化 → 単位球面上の一様分布 → 第1座標は Beta-like
    X = rng.standard_normal((n_samples, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    samples = X[:, 0]  # (n_samples,)

    # 初期境界: サンプルの分位数で等確率に分割
    pct = np.linspace(0.0, 100.0, levels + 1)
    boundaries = np.percentile(samples, pct).astype(np.float64)
    boundaries[0] = -1.0
    boundaries[-1] = 1.0

    centroids = np.zeros(levels, dtype=np.float64)

    for _ in range(n_iter):
        # 各サンプルを最近傍バケットに割り当て
        idx = np.searchsorted(boundaries[1:-1], samples)  # (n_samples,)

        # セントロイド = バケット内サンプルの平均
        for k in range(levels):
            mask = idx == k
            if mask.any():
                centroids[k] = samples[mask].mean()
            else:
                centroids[k] = (boundaries[k] + boundaries[k + 1]) / 2.0

        # 境界 = 隣接セントロイドの中点 (Voronoi 更新)
        boundaries[1:-1] = (centroids[:-1] + centroids[1:]) / 2.0

    return centroids.astype(np.float32), boundaries.astype(np.float32)


# コードブックのキャッシュ (同じ (bits, d) の再計算を避ける)
_codebook_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def get_codebook(bits: int, d: int) -> tuple[np.ndarray, np.ndarray]:
    """キャッシュ付きコードブック取得"""
    key = (bits, d)
    if key not in _codebook_cache:
        _codebook_cache[key] = compute_lloyd_max_codebook(bits, d)
    return _codebook_cache[key]


# ============================================================
# Stage 1: TurboQuantMSE
# ============================================================

class TurboQuantMSE:
    """
    ランダム直交回転 + Lloyd-Max スカラー量子化 (Stage 1)

    入力ベクトルを単位球面に正規化してから量子化するため、
    分布が解析的に既知 (Beta 分布) となり学習・チューニング不要。
    """

    def __init__(self, d: int, bits: int = 4, seed: int = 42) -> None:
        self.d = d
        self.bits = bits
        self.levels = 2 ** bits

        # ランダム直交行列 R ∈ R^{d×d} (QR 分解で生成)
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        self.R: np.ndarray = Q.astype(np.float32)  # (d, d)

        # Lloyd-Max コードブック (Beta 分布向け)
        self.centroids, self.boundaries = get_codebook(bits, d)

    def encode(self, vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Args:
            vectors: (N, d) float32

        Returns:
            codes:  (N, d) uint8  各座標の量子化インデックス
            norms:  (N,)   float32  各ベクトルの L2 ノルム γ
        """
        norms = np.linalg.norm(vectors, axis=1)  # (N,)

        # ゼロベクトルのガード
        safe_norms = np.where(norms > 1e-10, norms, 1.0)

        # 単位球面に正規化 → 座標が Beta 分布に従う (データ非依存)
        x_hat = vectors / safe_norms[:, None]  # (N, d)

        # ランダム直交回転
        x_rot = x_hat @ self.R.T  # (N, d)

        # Lloyd-Max 量子化: boundaries で二分探索
        # boundaries[1:-1] に対して searchsorted → [0, levels-1] のインデックス
        codes = np.searchsorted(
            self.boundaries[1:-1],  # (levels-1,) 内部境界
            x_rot,                  # (N, d)
        ).astype(np.uint8)          # (N, d)
        codes = np.clip(codes, 0, self.levels - 1)

        return codes, norms.astype(np.float32)

    def decode(self, codes: np.ndarray, norms: np.ndarray) -> np.ndarray:
        """
        Args:
            codes:  (N, d) uint8
            norms:  (N,)   float32

        Returns:
            vectors: (N, d) float32  Stage 1 の近似復元ベクトル
        """
        # 量子化レベルをセントロイド値に変換 (回転空間)
        x_rot_hat = self.centroids[codes]  # (N, d)

        # 回転を元に戻す: x̂ ≈ x_rot_hat @ R  (R^T の逆 = R なので x_hat = R^T x_rot)
        # 行ベクトル表現: x_hat = x_rot @ R  (= (R^T x_rot^T)^T)
        x_hat = x_rot_hat @ self.R  # (N, d)

        # ノルムを元に戻す
        return (x_hat * norms[:, None]).astype(np.float32)

    def inner_product_scores(
        self,
        query: np.ndarray,
        codes: np.ndarray,
        norms: np.ndarray,
    ) -> np.ndarray:
        """
        クエリ q と圧縮 DB ベクトル群の内積を近似計算 (Stage 1 のみ)

        <q, k_mse> = γ_k · <q, R^T centroids[codes_k]>
                   = γ_k · <R·q, centroids[codes_k]>   (回転空間で計算)

        Args:
            query:  (d,)   float32
            codes:  (N, d) uint8
            norms:  (N,)   float32

        Returns:
            scores: (N,) float32
        """
        # クエリを回転空間に変換: q_rot = R · q (行ベクトル: q @ R.T)
        q_rot = query @ self.R.T  # (d,)

        # 回転空間での内積: sum_i centroids[codes_i] * q_rot_i
        dot_rot = (self.centroids[codes] * q_rot).sum(axis=1)  # (N,)

        return (dot_rot * norms).astype(np.float32)


# ============================================================
# Stage 2: TurboQuantProd (QJL 残差補正)
# ============================================================

class TurboQuantProd:
    """
    Stage 1 (TurboQuantMSE) + Stage 2 (QJL 残差補正) による不偏内積推定器

    不偏推定式 (論文 Theorem 3.1):
      <q, k> ≈ <q, k_mse> + √(π/2) · ||e_k|| / m · sign(S·e_k)^T (S·q)

    ここで:
      k_mse = Stage 1 の復元ベクトル
      e_k   = k − k_mse  (量子化残差, 原空間)
      S     ∈ R^{m×d}, S_ij ~ N(0, 1)  (ランダムガウス行列)
      m     = 投影次元数 (デフォルト: d)

    導出:
      S_i ~ N(0, I_d) のとき
      E[sign(<S_i, e>) · <S_i, q>] = √(2/π) · <e, q> / ||e||
      → <e, q> ≈ √(π/2) · ||e|| / m · Σ_i sign(<S_i, e>) · <S_i, q>
    """

    def __init__(
        self,
        d: int,
        bits: int = 4,
        proj_dim: int | None = None,
        seed: int = 42,
    ) -> None:
        self.d = d
        self.bits = bits
        self.proj_dim = proj_dim if proj_dim is not None else d  # m

        # Stage 1
        self.mse = TurboQuantMSE(d, bits, seed)

        # QJL 投影行列 S: (m, d), S_ij ~ N(0, 1)
        rng = np.random.default_rng(seed + 999)
        self.S: np.ndarray = rng.standard_normal(
            (self.proj_dim, d)
        ).astype(np.float32)

    def encode(self, vectors: np.ndarray) -> dict:
        """
        Args:
            vectors: (N, d) float32

        Returns dict:
            codes:           (N, d) uint8   Stage 1 量子化インデックス
            norms:           (N,)   float32  L2 ノルム γ
            residual_norms:  (N,)   float32  ||e|| = ||k − k_mse||
            residual_signs:  (N, m) int8     sign(S · e) ∈ {−1, +1}
        """
        # Stage 1
        codes, norms = self.mse.encode(vectors)

        # 残差 e = k − k_mse (原空間で計算)
        k_mse = self.mse.decode(codes, norms)       # (N, d)
        residuals = vectors - k_mse                  # (N, d)

        # ||e||
        residual_norms = np.linalg.norm(residuals, axis=1).astype(np.float32)

        # Stage 2: sign(S @ e)
        projected = residuals @ self.S.T             # (N, m)
        residual_signs = np.sign(projected).astype(np.int8)
        # sign(0) → +1 に処理 (零ベクトルの外積推定に影響しないよう)
        residual_signs[residual_signs == 0] = 1

        return {
            "codes": codes,                  # (N, d) uint8
            "norms": norms,                  # (N,)   float32
            "residual_norms": residual_norms, # (N,)   float32
            "residual_signs": residual_signs, # (N, m) int8
        }

    def inner_product_scores(
        self,
        query: np.ndarray,
        encoded: dict,
    ) -> np.ndarray:
        """
        不偏内積推定:
          <q, k> ≈ <q, k_mse> + √(π/2) · ||e|| / m · sign(S·e)^T (S·q)

        Args:
            query:   (d,) float32
            encoded: encode() の返り値

        Returns:
            scores: (N,) float32
        """
        codes          = encoded["codes"]
        norms          = encoded["norms"]
        residual_norms = encoded["residual_norms"]
        residual_signs = encoded["residual_signs"]
        m = residual_signs.shape[1]

        # Stage 1 寄与: <q, k_mse>
        ip1 = self.mse.inner_product_scores(query, codes, norms)  # (N,)

        # Stage 2 寄与: √(π/2) · ||e|| / m · sign(S·e)^T (S·q)
        q_proj = query @ self.S.T  # (m,)  S·q
        sign_dot = residual_signs.astype(np.float32) @ q_proj  # (N,)  sign(Se)^T (Sq)
        ip2 = np.sqrt(np.pi / 2.0) / m * residual_norms * sign_dot  # (N,)

        return (ip1 + ip2).astype(np.float32)

    def decode(self, encoded: dict) -> np.ndarray:
        """Stage 1 の近似復元 (Stage 2 は内積推定専用)"""
        return self.mse.decode(encoded["codes"], encoded["norms"])

    def memory_bytes(self, encoded: dict) -> dict[str, int]:
        """各成分のメモリ使用量 (bytes)"""
        codes = encoded["codes"]
        N = codes.shape[0]
        return {
            # uint8 に格納しているが理論的には bits/8 bytes/coord
            "codes_actual": codes.nbytes,
            "codes_theoretical": N * self.d * self.bits // 8,
            "norms": encoded["norms"].nbytes,
            "residual_norms": encoded["residual_norms"].nbytes,
            # int8 に格納しているが理論的には 1/8 bytes/dim
            "residual_signs_actual": encoded["residual_signs"].nbytes,
            "residual_signs_theoretical": N * self.proj_dim // 8,
        }


# ============================================================
# TurboQuant ベクトル検索インデックス
# ============================================================

class TurboQuantIndex:
    """
    TurboQuant を使った近似最近傍検索インデックス

    特長:
    - 学習不要・データ非依存 (コードブックは Beta 分布から事前計算)
    - インデックス構築が即座に完了 (k-means 不要)
    - 内積ベースの近似最近傍探索
    - 理論的圧縮率: ≈ 32 / (bits + 1)

    使い方:
        index = TurboQuantIndex(d=128, bits=4)
        index.build(db_vectors)           # インデックス構築
        results = index.search(query, 10) # top-10 検索
    """

    def __init__(
        self,
        d: int,
        bits: int = 4,
        proj_dim: int | None = None,
        seed: int = 42,
    ) -> None:
        self.d = d
        self.bits = bits
        self.encoder = TurboQuantProd(d, bits, proj_dim, seed)
        self._encoded: dict | None = None

    def build(self, vectors: np.ndarray) -> None:
        """
        インデックス構築 (学習不要・即時完了)

        Args:
            vectors: (N, d) float32
        """
        assert vectors.ndim == 2 and vectors.shape[1] == self.d
        self._encoded = self.encoder.encode(vectors.astype(np.float32))

        # 圧縮率の計算
        N = vectors.shape[0]
        original = N * self.d * 4  # float32: 4 bytes
        mem = self.encoder.memory_bytes(self._encoded)
        compressed_theoretical = (
            mem["codes_theoretical"]
            + mem["norms"]
            + mem["residual_norms"]
            + mem["residual_signs_theoretical"]
        )
        self._compression_ratio = original / compressed_theoretical

    def search(self, query: np.ndarray, top_k: int = 10) -> np.ndarray:
        """
        近似最近傍検索 (内積スコア降順)

        Args:
            query:  (d,) float32
            top_k:  返す上位件数

        Returns:
            indices: (top_k,)  スコア降順のインデックス
        """
        if self._encoded is None:
            raise RuntimeError("build() を先に呼んでください")

        scores = self.encoder.inner_product_scores(
            query.astype(np.float32), self._encoded
        )
        return np.argsort(-scores)[:top_k]

    @property
    def compression_ratio(self) -> float:
        """理論的圧縮率 (original / compressed)"""
        if self._encoded is None:
            return float("nan")
        return self._compression_ratio
