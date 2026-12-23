"""Lightweight CPU verification tests for FastConformer-TDT (fast to run locally).

Full-scale GPU/DDP, multi-step training, and dataset integration tests run on Kaggle.
"""

import math
import torch
import torch.nn.functional as F

from fastconformer_tdt.config import FastConformerTDTConfig, TrainConfig
from fastconformer_tdt.data.collate import collate_tdt_batch
from fastconformer_tdt.models import (
    CausalSlidingWindowAttention,
    ChunkedBlockSelfAttention,
    FastConformerTDT,
    GDN2HybridPredictionNetwork,
    tdt_loss_fp32,
)
from fastconformer_tdt.preprocessing.text import normalize_text_for_mode
from fastconformer_tdt.training.metrics import compute_dual_cer_wer, compute_duration_stats
from fastconformer_tdt.training.optim import partition_parameters_for_muonp


def _brute_force_tdt_nll(tok_logits, dur_logits, target, T, durations):
    """Exact recursive enumeration of all valid TDT paths for one sample."""
    log_pt = F.log_softmax(tok_logits.double(), dim=-1)
    log_pd = F.log_softmax(dur_logits.double(), dim=-1)
    mask = torch.tensor([d == 0 for d in durations], dtype=torch.bool)
    log_pdb = F.log_softmax(dur_logits.double().masked_fill(mask, float("-inf")), dim=-1)
    U = len(target)

    def dfs(t, u):
        terms = []
        # Blank transitions (d > 0)
        for k, d in enumerate(durations):
            if d == 0:
                continue
            lp = log_pt[t, u, 0].item() + log_pdb[t, u, k].item()
            if t + d < T:
                terms.append(lp + dfs(t + d, u))
            elif u == U:
                terms.append(lp)
        # Label transitions (u < U, all d)
        if u < U:
            y = target[u]
            for k, d in enumerate(durations):
                if t + d < T:
                    lp = log_pt[t, u, y].item() + log_pd[t, u, k].item()
                    terms.append(lp + dfs(t + d, u + 1))
        if not terms:
            return float("-inf")
        m = max(terms)
        return m + math.log(sum(math.exp(x - m) for x in terms))

    return -dfs(0, 0)


def test_exact_param_counts_48m():
    cfg = FastConformerTDTConfig()
    model = FastConformerTDT(cfg)
    enc_params = sum(p.numel() for p in model.encoder.parameters())
    emb_params = sum(p.numel() for p in model.decoder.token_embedding.parameters())
    dec_params = sum(p.numel() for p in model.decoder.parameters())
    joint_params = sum(p.numel() for p in model.joint.parameters())
    total_params = sum(p.numel() for p in model.parameters())

    assert enc_params == 44_821_248
    assert emb_params == 327_680
    assert dec_params == 3_139_980
    assert joint_params == 461_829
    assert total_params == 48_423_057
    assert cfg.vocab_size == 1280
    assert cfg.total_subsampling_factor == 8
    assert math.isclose(cfg.frame_duration_sec, 0.08)


def test_config_and_text_defaults():
    tcfg = TrainConfig()
    assert tcfg.text_mode == "pnc"
    assert tcfg.numbers_to_words is False
    assert tcfg.amp_dtype == "fp16"
    assert tcfg.optimizer_type == "muonp"
    out = normalize_text_for_mode("Halo Rp50.000, literally vibe banget! 2026?")
    assert "50.000" in out
    assert "2026" in out
    assert "Halo" in out


def test_decoupled_attention_and_causal_window_step():
    torch.manual_seed(0)
    enc_attn = ChunkedBlockSelfAttention(256, num_heads=6, head_dim=64, block_size=16, dropout=0.0)
    x = torch.randn(2, 20, 256)
    y = enc_attn(x, lengths=torch.tensor([20, 12]))
    assert y.shape == (2, 20, 256)

    dec_attn = CausalSlidingWindowAttention(64, num_heads=2, head_dim=32, window_size=6, dropout=0.0).eval()
    xd = torch.randn(1, 14, 64)
    full_out = dec_attn(xd)
    # Causality check
    xd2 = xd.clone()
    xd2[:, 8:] += 10.0
    assert torch.allclose(dec_attn(xd2)[:, :8], full_out[:, :8], atol=1e-5)
    # Step vs forward check + bounded KV cache
    cache = None
    step_outs = []
    for t in range(14):
        st, cache = dec_attn.step(xd[:, t : t + 1], kv_cache=cache)
        assert cache[0].shape[2] <= 5
        step_outs.append(st)
    assert torch.allclose(torch.cat(step_outs, dim=1), full_out, atol=1e-5)


def test_gdn2_decoder_causality_and_step_equivalence():
    torch.manual_seed(1)
    cfg = FastConformerTDTConfig(
        pred_dim=64,
        pred_num_layers=4,
        pred_num_heads=2,
        pred_head_dim=32,
        gdn_g_rank=16,
        pred_attn_window_size=6,
        vocab_size=32,
        block_dropout=0.0,
        ffn_hidden_dropout=0.0,
    )
    dec = GDN2HybridPredictionNetwork(cfg).eval()
    toks = torch.randint(0, 32, (2, 12))
    full_out = dec(toks)
    # Causality
    toks2 = toks.clone()
    toks2[:, 7:] = (toks2[:, 7:] + 1) % 32
    assert torch.allclose(dec(toks2)[:, :7], full_out[:, :7], atol=1e-5)
    # Step vs forward
    state = dec.init_state(2, toks.device, full_out.dtype)
    outs = []
    for t in range(12):
        o, state = dec.step(toks[:, t], state=state)
        outs.append(o.unsqueeze(1))
    assert state[0][3].dtype == torch.float32
    assert state[3][0].shape[2] <= 5
    assert torch.allclose(torch.cat(outs, dim=1), full_out, atol=1e-4)


def test_tdt_loss_matches_brute_force_and_edge_cases():
    torch.manual_seed(42)
    durations = (0, 1, 2)
    tok = torch.randn(2, 3, 3, 4, dtype=torch.float64, requires_grad=True)
    dur = torch.randn(2, 3, 3, 3, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[1, 2], [3, 0]], dtype=torch.long)
    enc_lens = torch.tensor([3, 2], dtype=torch.long)
    tgt_lens = torch.tensor([2, 1], dtype=torch.long)

    loss_vec = tdt_loss_fp32(
        tok, dur, targets, enc_lens, tgt_lens, durations=durations, reduction="none"
    )
    exp0 = _brute_force_tdt_nll(tok[0], dur[0], [1, 2], 3, durations)
    exp1 = _brute_force_tdt_nll(tok[1], dur[1], [3], 2, durations)
    assert math.isclose(loss_vec[0].item(), exp0, abs_tol=1e-6)
    assert math.isclose(loss_vec[1].item(), exp1, abs_tol=1e-6)

    # Empty target & short T=1 overshoot
    tok_s = torch.randn(1, 1, 1, 4, dtype=torch.float32)
    dur_s = torch.randn(1, 1, 1, 5, dtype=torch.float32)
    loss_s = tdt_loss_fp32(
        tok_s,
        dur_s,
        torch.zeros((1, 0), dtype=torch.long),
        torch.tensor([1]),
        torch.tensor([0]),
        durations=(0, 1, 2, 3, 4),
    )
    assert torch.isfinite(loss_s)


def test_optim_partition_and_chunked_loss_and_loop_guard():
    cfg = FastConformerTDTConfig(
        num_layers=2,
        hidden_dim=32,
        num_heads=2,
        head_dim=16,
        ff_mult=2,
        pred_dim=32,
        pred_num_layers=4,
        pred_num_heads=2,
        pred_head_dim=16,
        gdn_g_rank=8,
        pred_attn_window_size=6,
        joint_dim=32,
        vocab_size=32,
        attention_block_size=16,
        block_dropout=0.0,
        ffn_hidden_dropout=0.0,
        output_dropout=0.0,
    )
    model = FastConformerTDT(cfg)
    groups = partition_parameters_for_muonp(model, muon_decoder=True)
    all_ids = [id(p) for p in model.parameters() if p.requires_grad]
    part_ids = [id(p) for g in groups.values() for p in g]
    assert len(part_ids) == len(set(part_ids)) == len(all_ids)
    muon_ids = {id(p) for p in groups["muon"]}
    for name, p in model.named_parameters():
        if any(
            bad in name
            for bad in (
                "b_proj", "w_proj", "g_a_proj", "g_b_proj", "o_gate_proj",
                "q_conv", "k_conv", "v_conv", "A_log", "dt_bias",
                "token_embedding", "input_linear", "enc_proj", "pred_proj", "joint_out",
                "norm", ".bias",
            )
        ):
            assert id(p) not in muon_ids, f"{name} must not be in MuonP!"

    # Chunked vs unchunked loss equivalence
    feats = torch.randn(4, 24, 320)
    flens = torch.tensor([24, 20, 16, 12])
    tgts = torch.randint(1, 32, (4, 5))
    tlens = torch.tensor([5, 4, 3, 2])
    model.eval()
    l_full = model.compute_loss(feats, flens, tgts, tlens, tdt_chunk_size=None)["loss"]
    l_chk = model.compute_loss(feats, flens, tgts, tlens, tdt_chunk_size=2)["loss"]
    assert torch.allclose(l_full, l_chk, atol=1e-5)

    # Loop guard test when Joint always emits (tok=5, d=0)
    model.joint.forward_step = lambda e, p: (
        torch.nn.functional.one_hot(torch.tensor([5]), 32).float() * 10.0,
        torch.nn.functional.one_hot(torch.tensor([0]), 5).float() * 10.0,
    )
    res = model.greedy_decode(feats[:1], torch.tensor([12]), max_symbols_per_step=3)
    assert len(res[0].token_ids) <= 3 * 3  # 12 frames -> 3 enc frames -> <= 9 tokens
    stats = compute_duration_stats(res, durations=cfg.durations)
    assert math.isclose(sum(stats["duration_hist"].values()), 1.0)

    # Dual WER/CER
    dual = compute_dual_cer_wer(
        ["Halo, literally vibe banget!"],
        ["halo literally vibe banget"],
    )
    assert dual["pnc_wer"] > 0.0
    assert dual["norm_wer"] == 0.0

    # Empty target collation
    b = collate_tdt_batch([
        {"waveform": torch.zeros(1600), "tokens": torch.tensor([1, 2]), "text": "ab"},
        {"waveform": torch.zeros(800), "tokens": torch.zeros(0, dtype=torch.long), "text": ""},
    ])
    assert b["targets"].shape == (2, 2)
    assert b["target_lengths"].tolist() == [2, 0]
