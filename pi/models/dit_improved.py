"""MMDiT-Micro 改进版：支持 per-sample 联合 self-attention mask（文本左右路由）。

背景（docs/65 §6.2 G1）
-----------------------
`pi.models.dit.MMDiTMicro` 的序列布局为 ``[text(L); slot(K)]``，文本与 slot
在同一次 self-attention 里双向交互。GEN-2/GEN-3 要在 T-VAE 的 8×8 latent 网格上
做**左右物体文本路由**：左半 grid 的 slot 只看左短语，右半只看右短语，同时所有
slot 之间保持全连接（slot 内部双向）；文本 token 之间保持全量双向。

设计约束
--------
- `MMDiTMicroRouting` 与 `pi.models.dit.MMDiTMicro` 的 **state_dict 严格一致**：
  不新增任何可学习参数/buffer。mask 只是 forward 的运行时输入，因此
  `scripts/eval_multiobject_res.py` 的 `load_ae_models`（用 `MMDiTMicro` 构建）
  仍能 `load_state_dict` 加载 gen2/3/4 的 ckpt。
- `MMDiTMicro` 原文件/原行为完全不动；本文件是独立的新类。

Mask 约定
---------
- 序列索引 ``0..L-1`` 是文本 token，``L..L+K-1`` 是 slot token。
- T-VAE 8×8 网格：``slot k = row*8 + col``；``col < 4`` 为左 slot，``col >= 4``
  为右 slot（``grid_w`` 可配置，默认 8）。
- 左 slot 允许：左短语 token + 全部 slot token（含自身）；
  右 slot 允许：右短语 token + 全部 slot token（含自身）；
  文本 token 允许：全部文本 token（文本内部双向），不看 slot。
- 文本按 `render_text_mo` 的 ``"a red cube and a blue sphere"`` 用 ``" and "``
  切分；若文本里没有 ``" and "``（例如 text_drop 的 ``"a shape"``），左右两边
  都看全部文本 token。
- `build_route_mask` 默认返回**加性 mask**：允许位置 0，禁止位置 ``-inf``，
  形状 ``(B, L+K, L+K)``；``additive=False`` 时返回 bool（True=允许）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pi.models.dit import DiTConfig, MMDiTMicro, TimestepEmbedder, modulate


class AttentionMasked(nn.Module):
    """与 `pi.models.dit.Attention` 参数布局完全一致，额外支持 attn_mask。

    attn_mask:
      - bool ``(B, L, S)``：True = 允许 attend（PyTorch SDPA 语义）；
      - float 加性 ``(B, L, S)``：直接加到 attention logits（0 / -inf）；
      - 也接受可 broadcast 到 ``(B, heads, L, S)`` 的形状。
    """

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)

    def forward(self, x, attn_mask: torch.Tensor | None = None):
        b, n, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, n, self.h, c // self.h).transpose(1, 2)
        k = k.view(b, n, self.h, c // self.h).transpose(1, 2)
        v = v.view(b, n, self.h, c // self.h).transpose(1, 2)
        if attn_mask is not None:
            # SDPA 要求 mask 可 broadcast 到 (B, heads, L, S)；把 3D (B,L,S) 显式
            # 扩成 (B,1,L,S)，否则当 B != heads 时会被错误地按 (B,L,S) 对齐而报错。
            if attn_mask.dim() == 2:
                attn_mask = attn_mask[None, None, :, :]
            elif attn_mask.dim() == 3:
                attn_mask = attn_mask[:, None, :, :]
            if attn_mask.dtype != torch.bool:
                # SDPA 的 float mask 需要与 query 同 dtype（bf16 autocast 下尤其重要）。
                attn_mask = attn_mask.to(dtype=q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class BlockRouting(nn.Module):
    """adaLN-Zero + 联合注意力（与 `pi.models.dit.Block` 同参数布局），可传 mask。"""

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        w = cfg.width
        self.n1 = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.attn = AttentionMasked(w, cfg.heads)
        self.n2 = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        h = int(w * cfg.mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(w, h), nn.GELU(approximate="tanh"), nn.Linear(h, w))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(w, 6 * w))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)
        self.dropout = float(getattr(cfg, "dropout", 0.0))

    def forward(self, x, c, attn_mask: torch.Tensor | None = None):
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        a = self.attn(modulate(self.n1(x), s1, sc1), attn_mask=attn_mask)
        a = F.dropout(a, p=self.dropout, training=self.training)
        x = x + g1[:, None] * a
        m = self.mlp(modulate(self.n2(x), s2, sc2))
        m = F.dropout(m, p=self.dropout, training=self.training)
        x = x + g2[:, None] * m
        return x


def _as_additive_mask(mask: torch.Tensor | None, seq_len: int, device) -> torch.Tensor | None:
    """把 bool 路由 mask 转成 0/-inf 加性 mask；float mask 原样（转 float32）。"""
    if mask is None:
        return None
    m = mask.to(device)
    if m.dtype == torch.bool:
        m = torch.zeros(m.shape, dtype=torch.float32, device=m.device).masked_fill_(
            ~m, float("-inf"))
    else:
        m = m.float()
    if m.shape[-2] != seq_len or m.shape[-1] != seq_len:
        raise ValueError(
            f"attn mask 末两维必须为 (L+K, L+K)=({seq_len},{seq_len})，实际 {tuple(m.shape)}")
    return m


def _combine_masks(route_mask: torch.Tensor | None,
                   attn_bias: torch.Tensor | None,
                   seq_len: int, device) -> torch.Tensor | None:
    """路由 bool/additive mask 与额外 additive bias 合并（相加）。"""
    m = _as_additive_mask(route_mask, seq_len, device)
    if attn_bias is not None:
        ab = _as_additive_mask(attn_bias, seq_len, device)
        m = ab if m is None else m + ab
    return m


class MMDiTMicroRouting(MMDiTMicro):
    """MMDiT-Micro + per-sample attention mask；state_dict 与 MMDiTMicro 一致。

    forward 新增：
      - ``route_mask``: bool ``(B, L+K, L+K)``，True = 允许（用 build_route_mask 生成）；
      - ``attn_bias``: float 加性 ``(B, L+K, L+K)``（0 / -inf），可与 route_mask 叠加。
    两者都为 None 时，数值行为与 `MMDiTMicro.forward` 完全一致（同样的 attention，
    只是走 AttentionMasked，不带 mask）。
    """

    def __init__(self, cfg: DiTConfig, text_encoder=None):
        # 刻意复制 MMDiTMicro.__init__（而不是 super().__init__ 后替换 blocks）：
        # 两者初始化消耗的随机数序列完全一致，因此同一 seed 下 GEN-2/3 与 GEN-0
        # 的初始权重逐元素相同，消融只差"是否使用路由 mask"。
        nn.Module.__init__(self)
        self.cfg = cfg
        self.text_encoder = text_encoder
        self.in_proj = nn.Linear(cfg.prim_dim, cfg.width)
        self.slot_emb = nn.Parameter(torch.randn(cfg.n_slots, cfg.width) * 0.02)
        self.text_proj = nn.Linear(cfg.text_width, cfg.width)
        self.t_embed = TimestepEmbedder(cfg.width)
        # 参数名/形状与 Block 完全一致，仅把 Attention 换成支持 mask 的版本。
        self.blocks = nn.ModuleList([BlockRouting(cfg) for _ in range(cfg.depth)])
        self.norm_out = nn.LayerNorm(cfg.width, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(cfg.width, 2 * cfg.width))
        self.out = nn.Linear(cfg.width, cfg.prim_dim)
        nn.init.zeros_(self.ada_out[1].weight)
        nn.init.zeros_(self.ada_out[1].bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z, t, text_ids=None, text_mask=None, text_emb=None,
                attn_bias: torch.Tensor | None = None,
                route_mask: torch.Tensor | None = None):
        """z: (B,K,prim_dim)  t: (B,)  text_ids: (B,L)；返回速度场 v: (B,K,prim_dim)。"""
        if text_emb is None:
            if text_ids is None:
                raise ValueError("text_ids 与 text_emb 至少给一个")
            text_emb = self.text_encoder(text_ids, text_mask)
        te = self.text_proj(text_emb)                        # (B,L,W)

        k = z.shape[1]
        x = self.in_proj(z) + self.slot_emb[None, :k]        # (B,K,W)
        x = torch.cat([te, x], dim=1)                        # (B,L+K,W)

        mask = _combine_masks(route_mask, attn_bias, x.shape[1], x.device)

        c = self.t_embed(t)                                  # (B,W)
        for blk in self.blocks:
            x = blk(x, c, attn_mask=mask)
        s, sc = self.ada_out(c).chunk(2, dim=-1)
        x = modulate(self.norm_out(x), s, sc)
        v = self.out(x[:, te.shape[1]:])                     # 只取基元部分
        return v


# ---------------------------------------------------------------------------
# 文本路由 mask 工具（GEN-2/GEN-3/GEN-4）
# ---------------------------------------------------------------------------
def build_route_mask(texts, vocab, text_len: int, n_slots: int, device="cpu",
                     additive: bool = True, grid_w: int = 8,
                     dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """按「左 slot 只看左短语 / 右 slot 只看右短语」构造联合 attention mask。

    参数
    ----
    texts : list[str] | str
        由 `render_text_mo` 生成的文本，例如 "a red cube and a blue sphere"；
        没有 " and " 时（如 "a shape"）左右 slot 都看全部文本 token。
    vocab : 具有 ``encode(text, max_len) -> (ids, mask)`` 的词表（mo2 用 SimpleVocab）。
    text_len : L，文本 token 槽位数（含 padding）。
    n_slots : K，slot 数（T-VAE 为 64）。
    device : 输出张量所在设备。
    additive : True → float mask，允许 0 / 禁止 -inf；False → bool mask，True=允许。
    grid_w : 网格列数；slot k = row*grid_w + col，col < grid_w//2 为左，其余为右。

    返回
    ----
    (B, L+K, L+K) mask。
    """
    if isinstance(texts, str):
        texts = [texts]
    texts = list(texts)
    B = len(texts)
    L = int(text_len)
    K = int(n_slots)
    if K <= 0 or L <= 0:
        raise ValueError(f"text_len/n_slots 必须为正，实际 L={L} K={K}")
    if grid_w <= 0 or K % grid_w != 0:
        raise ValueError(f"n_slots={K} 不能被 grid_w={grid_w} 整除")
    half = grid_w // 2

    if additive:
        mask = torch.full((B, L + K, L + K), float("-inf"), dtype=dtype)
    else:
        mask = torch.zeros((B, L + K, L + K), dtype=torch.bool)
    allow = 0 if additive else True

    for bi, text in enumerate(texts):
        _, valid = vocab.encode(text, max_len=L)
        valid_pos = [j for j, ok in enumerate(valid) if ok]
        # 文本行 → 所有有效文本 token（文本内部双向；padding 不参与）
        mask[bi, :L, valid_pos] = allow

        if " and " in text:
            left_text, right_text = text.split(" and ", 1)
        else:
            left_text, right_text = None, None

        if left_text is None:
            left_pos = valid_pos                  # 无 and：两边都看全部有效文本
            right_pos = valid_pos
        else:
            left_n = len(left_text.split())
            right_start = left_n + 1            # 跳过 "and"
            right_n = len(right_text.split())
            left_pos = [j for j in range(min(left_n, L))]
            right_pos = [right_start + j for j in range(right_n) if right_start + j < L]

        for k in range(K):
            row_idx = L + k
            # 所有 slot token 之间全连接（含自身）
            mask[bi, row_idx, L:L + K] = allow
            col = k % grid_w
            pos = right_pos if col >= half else left_pos
            if pos:
                mask[bi, row_idx, pos] = allow

    return mask.to(device)


# ---------------------------------------------------------------------------
# π-native tokenizer（A2-CB）专用路由：按每个 slot 的 μ_x 符号分左右
# ---------------------------------------------------------------------------
def _text_token_layout(text: str, vocab, text_len: int):
    """返回 (ids, valid_pos, left_pos, right_pos)。

    文本按 ``" and "`` 切分；无 ``" and "`` 时左右都看全部有效文本。
    位置均为 token 下标（0..L-1）。
    """
    L = int(text_len)
    ids, valid = vocab.encode(text, max_len=L)
    valid_pos = [j for j, ok in enumerate(valid) if ok]
    if " and " in text:
        left_text, right_text = text.split(" and ", 1)
        left_n = len(left_text.split())
        right_start = left_n + 1            # 跳过 "and"
        right_n = len(right_text.split())
        left_pos = [j for j in range(min(left_n, L))]
        right_pos = [right_start + j for j in range(right_n) if right_start + j < L]
    else:
        left_pos = list(valid_pos)
        right_pos = list(valid_pos)
    return ids, valid_pos, left_pos, right_pos


def build_pi_route_mask(texts, vocab, text_len: int, slot_mu_x, device="cpu",
                        additive: bool = True, phrase_filter: str = "all",
                        dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """A2-CB π-native tokenizer 的左右文本路由 mask（按 slot 的 μ_x 符号）。

    参数
    ----
    texts : list[str] | str
        由 `render_text_mo` 生成的文本，例如 "a red cube and a blue sphere"。
    vocab : ``encode(text, max_len) -> (ids, mask)`` 词表。
    text_len : L，文本槽位数。
    slot_mu_x : (K,) 常数向量；slot k 的 μ_x 均值（真实 train latent encode 的
        ``mu[:, k, 0]`` 对样本取均值）。**<0 归左 slot，>=0 归右 slot**。
    device : 输出设备。
    additive : True → float 0/-inf；False → bool True=允许。
    phrase_filter : "all"（默认，piG1）| "shape"（piG2 简化消融：slot 只看短语中的
        shape 词；若短语没有 shape 词则退回全部 token，保证 "a shape" 不被全屏蔽）。
    """
    if isinstance(texts, str):
        texts = [texts]
    texts = list(texts)
    B = len(texts)
    L = int(text_len)
    sm = torch.as_tensor(slot_mu_x, dtype=torch.float32).detach().flatten()
    K = int(sm.numel())
    if K <= 0 or L <= 0:
        raise ValueError(f"text_len/slot 数必须为正，实际 L={L} K={K}")
    if phrase_filter not in ("all", "shape"):
        raise ValueError(f"phrase_filter 只支持 'all'/'shape'，得到 {phrase_filter!r}")
    from pi.data.shapes3d import SHAPE_NAMES
    shape_ids = {vocab.stoi[n] for n in SHAPE_NAMES if n in getattr(vocab, "stoi", {})}
    left_flags = (sm < 0).tolist()          # μ_x < 0 → 左；μ_x >= 0 → 右

    if additive:
        mask = torch.full((B, L + K, L + K), float("-inf"), dtype=dtype)
    else:
        mask = torch.zeros((B, L + K, L + K), dtype=torch.bool)
    allow = 0 if additive else True

    for bi, text in enumerate(texts):
        ids, valid_pos, left_pos, right_pos = _text_token_layout(text, vocab, L)
        # 文本 token → 所有有效文本 token（文本内部双向）；不看 slot
        mask[bi, :L, valid_pos] = allow

        if phrase_filter == "shape":
            def _filter_shape(pos):
                out = [j for j in pos if 0 <= j < len(ids) and ids[j] in shape_ids]
                return out if out else list(pos)   # 无 shape 词时退回全部（含 "a shape"）
            left_pos = _filter_shape(left_pos)
            right_pos = _filter_shape(right_pos)

        for k in range(K):
            row_idx = L + k
            # 所有 slot token 之间全连接（含自身）
            mask[bi, row_idx, L:L + K] = allow
            pos = left_pos if left_flags[k] else right_pos
            if pos:
                mask[bi, row_idx, pos] = allow

    return mask.to(device)


# ---------------------------------------------------------------------------
# 单元检查
# ---------------------------------------------------------------------------
def unit_check_route_mask() -> dict:
    """验证路由 mask 的关键语义：左 slot→右短语 -inf、左 slot→左短语 0。"""
    from pi.data.multiobject import build_mo_vocab

    vocab = build_mo_vocab()
    L, K = 24, 64
    text = "a red cube and a blue sphere"
    m = build_route_mask([text], vocab, L, K, device="cpu", additive=True)
    mb = build_route_mask([text], vocab, L, K, device="cpu", additive=False)
    NEG = float("-inf")

    # token 位置：[0]=a [1]=red [2]=cube [3]=and [4]=a [5]=blue [6]=sphere
    checks = {
        "left_slot<-left_phrase == 0": m[0, L + 0, 0].item() == 0.0,
        "left_slot<-left_shape_word == 0": m[0, L + 0, 2].item() == 0.0,
        "left_slot<-right_phrase == -inf": m[0, L + 0, 4].item() == NEG,
        "left_slot<-right_shape_word == -inf": m[0, L + 0, 6].item() == NEG,
        "right_slot<-right_phrase == 0": m[0, L + 63, 4].item() == 0.0,
        "right_slot<-left_phrase == -inf": m[0, L + 63, 0].item() == NEG,
        "slot<-all_slots == 0": m[0, L + 0, L + 63].item() == 0.0,
        "slot<-self == 0": m[0, L + 5, L + 5].item() == 0.0,
        "text<-text == 0": m[0, 0, 1].item() == 0.0,
        "text<-padding == -inf": m[0, 0, 10].item() == NEG,
        "text<-slot == -inf": m[0, 0, L].item() == NEG,
        "left_slot<-padding == -inf": m[0, L + 0, 10].item() == NEG,
        "bool_mask equals finite(additive)": bool(torch.equal(mb, torch.isfinite(m))),
    }
    # "a shape"（text_drop）：没有 and，左右 slot 都看全部文本
    m2 = build_route_mask(["a shape"], vocab, L, K, device="cpu")
    checks["a_shape left_slot<-text == 0"] = m2[0, L + 0, 0].item() == 0.0
    checks["a_shape right_slot<-text == 0"] = m2[0, L + 63, 1].item() == 0.0

    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise AssertionError("route mask unit check FAILED: " + ", ".join(bad))
    print("[unit_check_route_mask] PASS")
    for k, ok in checks.items():
        print(f"  [{ 'ok' if ok else 'FAIL' }] {k}")
    return checks


def unit_check_pi_route_mask() -> dict:
    """验证 A2-CB π 路由语义：左 slot→右短语 -inf、左 slot→左短语 0、slot→slot 全 0。"""
    from pi.data.multiobject import build_mo_vocab

    vocab = build_mo_vocab()
    L, K = 24, 32
    # 前 16 个 slot μ_x<0（左），后 16 个 >=0（右）
    slot_mu_x = torch.tensor([-1.0] * 16 + [1.0] * 16)
    text = "a red cube and a blue sphere"
    # token 位置：[0]=a [1]=red [2]=cube [3]=and [4]=a [5]=blue [6]=sphere
    m = build_pi_route_mask([text], vocab, L, slot_mu_x, device="cpu", additive=True)
    mb = build_pi_route_mask([text], vocab, L, slot_mu_x, device="cpu", additive=False)
    NEG = float("-inf")
    checks = {
        "left_slot<-left_phrase == 0": m[0, L + 0, 0].item() == 0.0,
        "left_slot<-left_shape_word == 0": m[0, L + 0, 2].item() == 0.0,
        "left_slot<-left_color_word == 0": m[0, L + 0, 1].item() == 0.0,
        "left_slot<-right_phrase == -inf": m[0, L + 0, 4].item() == NEG,
        "left_slot<-right_shape_word == -inf": m[0, L + 0, 6].item() == NEG,
        "right_slot<-right_phrase == 0": m[0, L + 16, 4].item() == 0.0,
        "right_slot<-right_shape_word == 0": m[0, L + 16, 6].item() == 0.0,
        "right_slot<-left_phrase == -inf": m[0, L + 16, 0].item() == NEG,
        "slot<-all_slots == 0": m[0, L + 0, L + 31].item() == 0.0,
        "slot<-self == 0": m[0, L + 5, L + 5].item() == 0.0,
        "text<-text == 0": m[0, 0, 1].item() == 0.0,
        "text<-slot == -inf": m[0, 0, L].item() == NEG,
        "bool_mask equals finite(additive)": bool(torch.equal(mb, torch.isfinite(m))),
    }
    # shape-only (piG2 简化)：左 slot 不再看 left color word，但仍看 left shape word
    ms = build_pi_route_mask([text], vocab, L, slot_mu_x, device="cpu",
                             additive=True, phrase_filter="shape")
    checks["shape_only left_slot<-left_shape == 0"] = ms[0, L + 0, 2].item() == 0.0
    checks["shape_only left_slot<-left_color == -inf"] = ms[0, L + 0, 1].item() == NEG
    checks["shape_only right_slot<-right_shape == 0"] = ms[0, L + 16, 6].item() == 0.0
    checks["shape_only right_slot<-right_color == -inf"] = ms[0, L + 16, 5].item() == NEG
    # "a shape"（text_drop）：没有 shape 词 → 退回全部有效 token
    m2 = build_pi_route_mask(["a shape"], vocab, L, slot_mu_x, device="cpu",
                             additive=True, phrase_filter="shape")
    checks["a_shape fallback left_slot<-text == 0"] = m2[0, L + 0, 0].item() == 0.0

    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise AssertionError("pi route mask unit check FAILED: " + ", ".join(bad))
    print("[unit_check_pi_route_mask] PASS")
    for k, ok in checks.items():
        print(f"  [{ 'ok' if ok else 'FAIL' }] {k}")
    return checks


def unit_check_state_dict() -> dict:
    """验证 MMDiTMicroRouting 与 MMDiTMicro 的 state_dict 完全一致，且无 mask 时等价。"""
    cfg = DiTConfig(width=32, depth=2, heads=2, n_slots=8, prim_dim=10,
                    text_len=8, text_width=16, text_depth=1, vocab_size=20)
    torch.manual_seed(123)
    base = MMDiTMicro(cfg, None)
    torch.manual_seed(123)
    routing = MMDiTMicroRouting(cfg, None)
    sa, sb = base.state_dict(), routing.state_dict()
    if list(sa.keys()) != list(sb.keys()):
        raise AssertionError("state_dict keys differ")
    for k in sa:
        if tuple(sa[k].shape) != tuple(sb[k].shape):
            raise AssertionError(f"shape mismatch at {k}")
        if not torch.equal(sa[k], sb[k]):
            raise AssertionError(f"same-seed init mismatch at {k}")
    # 载入同一权重后，mask=None 时输出应完全一致
    routing.load_state_dict(base.state_dict())
    torch.manual_seed(0)
    z = torch.randn(2, 8, 10)
    t = torch.rand(2)
    text_emb = torch.randn(2, 8, 16)
    with torch.no_grad():
        va = base(z, t, text_emb=text_emb)
        vb = routing(z, t, text_emb=text_emb)
    diff = (va - vb).abs().max().item()
    if diff > 1e-5:
        raise AssertionError(f"mask=None forward mismatch: max|diff|={diff}")
    print(f"[unit_check_state_dict] PASS  keys={len(sa)}  max|diff|={diff:.2e}")
    return {"n_keys": len(sa), "max_diff": diff}


if __name__ == "__main__":
    unit_check_state_dict()
    unit_check_route_mask()
    unit_check_pi_route_mask()
