"""P0 汇总：读取 A0 / R1' / A1a / A1b 的结果，套用 docs/24 §5 分流决策表。

产出 runs/p0/P0_summary.json + 控制台 markdown。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = r"D:\Pi\runs\p0"


def load(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def main():
    a0 = load(os.path.join(ROOT, "a0_roundtrip.json"))
    a0e = load(os.path.join(ROOT, "a0_encoder_attribution.json"))
    r1 = load(os.path.join(ROOT, "r1_diversity.json"))
    a1a = load(os.path.join(ROOT, "a1a_cfg", "summary.json"))
    a1b = load(os.path.join(ROOT, "a1b_compose", "summary.json"))

    out = {"a0": {}, "r1": {}, "a1a": {}, "a1b": {}, "decision": {}, "missing": []}

    # ---------- A0 ----------
    if a0:
        out["a0"] = {
            "heldout_roundtrip_both": a0["heldout_ceiling_both"],
            "seen_roundtrip_both": a0["test_seen_roundtrip"]["both"],
            "literal_verdict": a0["verdict"],
            "counter_shape_acc": a0["heldout_counter_object_decomp"]["shape_acc"],
            "counter_hue_acc": a0["heldout_counter_object_decomp"]["hue_acc"],
            "encoder_attribution": None,
        }
        if a0e:
            out["a0"]["encoder_attribution"] = {
                "real_enc_dec_counter_shape": a0e["real_heldout_enc_dec"]["counter_shape"],
                "b0_generated_decoder_only_counter_shape": a0e["b0_generated_decoder_only"]["counter_shape"],
                "b0_generated_then_enc_dec_counter_shape": a0e["b0_generated_then_enc_dec"]["counter_shape"],
            }
    else:
        out["missing"].append("a0")

    # ---------- R1' ----------
    if r1:
        out["r1"] = {
            "partial_over_full_ratio": r1["criteria"]["pix_div_ratio"],
            "ratio_ge_50x": r1["criteria"]["pix_div_ratio_ge_50x"],
            "gen_over_recon_sharpness": r1["sharpness_threeway"]["gen_over_recon"],
            "sharpness_gen_over_recon_ge_0.95": r1["criteria"]["sharpness_gen_over_recon_ge_0.95"],
            "collapse_retracted": r1["verdict"]["collapse_retracted"],
            "blur_attributed_to": r1["verdict"]["blur_attributed_to"],
        }
    else:
        out["missing"].append("r1")

    # ---------- A1a ----------
    if a1a:
        cfgs = a1a["cfgs"]
        rows = a1a["rows"]
        # 每 cfg 的 B0 最优 / partial 各臂
        per_cfg = {}
        for cfg in cfgs:
            inb = cfg < 5.0
            b0 = [r["G2_both"] for r in rows if r["cfg"] == cfg and r["kind"] == "B0"]
            partial = [r for r in rows if r["cfg"] == cfg and r["kind"] == "partial"]
            b0_best = max(b0) if b0 else None
            best_partial = max(partial, key=lambda r: r["G2_both"]) if partial else None
            beat = [r["arm"] for r in partial if b0_best is not None and r["G2_both"] >= b0_best]
            per_cfg[str(cfg)] = {
                "in_bounds": inb, "b0_best_G2": b0_best,
                "best_partial_arm": best_partial["arm"] if best_partial else None,
                "best_partial_G2": best_partial["G2_both"] if best_partial else None,
                "partial_arms_ge_B0": beat,
            }
        # S4 收窄判据：在 in-bounds cfg（1,3）里是否有 partial 臂 G2>=B0
        s4_narrow = False
        for cfg in cfgs:
            if cfg < 5.0:
                if per_cfg[str(cfg)]["partial_arms_ge_B0"]:
                    s4_narrow = True
        out["a1a"] = {"per_cfg": per_cfg, "s4_needs_narrowing_in_bounds": s4_narrow,
                      "note": "cfg>=5 越界，不作改进证据"}
    else:
        out["missing"].append("a1a")

    # ---------- A1b ----------
    if a1b:
        eff = []
        arms_summary = {}
        for arm, r in a1b["arms"].items():
            arms_summary[arm] = {"kind": r["kind"], "G1_compose": r["G1_compose_both"],
                                 "G2_compose": r["G2_compose_both"],
                                 "weight": r["weight"]["wc"], "weight2": r["weight"]["ws"]}
            if r["kind"] == "partial" and r.get("criterion", {}).get("effective"):
                eff.append(arm)
        out["a1b"] = {"b0_best_single_prompt_G2": a1b.get("b0_best", {}).get("G2_both"),
                      "arms": arms_summary, "effective_partial_arms": eff,
                      "any_effective": bool(eff)}
    else:
        out["missing"].append("a1b")

    # ---------- 决策（docs/24 §5）----------
    dec = {}
    if out["a0"]:
        enc = out["a0"]["encoder_attribution"]
        if enc is not None:
            decoder_capable = enc["b0_generated_decoder_only_counter_shape"] > 0.30
            enc_collapse = enc["b0_generated_then_enc_dec_counter_shape"] < 0.15
            dec["A0_interpretation"] = (
                "LITERAL severe (<0.75) BUT encoder-side: decoder-only generation counter_shape=%.3f, "
                "re-encode collapses to %.3f => tokenizer/decoder 不封顶 G2；不上调为“暂停架构分流”"
                % (enc["b0_generated_decoder_only_counter_shape"],
                   enc["b0_generated_then_enc_dec_counter_shape"])
                if (decoder_capable and enc_collapse) else
                "LITERAL verdict=%s; encoder/decoder 归因见 JSON" % out["a0"]["literal_verdict"])
            dec["tokenizer_caps_G2"] = bool(not decoder_capable)
        else:
            dec["A0_interpretation"] = "literal verdict=%s（无 encoder 归因）" % out["a0"]["literal_verdict"]
            dec["tokenizer_caps_G2"] = bool(out["a0"]["literal_verdict"] == "severe")

    if out["a1b"]:
        dec["A1b_pass"] = out["a1b"]["any_effective"]
    dec["B2_T_Patch"] = "未跑（docs/24 §4 P2，并行不 gate；本轮 P0 未含）"

    # 分流结论
    if out.get("a1b", {}).get("any_effective"):
        dec["branch"] = "A1b 达标 → 不改架构；以 A1b 为 Ours，≥3 种子 + Holm–Bonferroni 重做正式对照，B2 作主流对照。"
    elif out["a0"].get("tokenizer_caps_G2"):
        dec["branch"] = "A0 真严重（tokenizer 封顶 G2）→ 先修 tokenizer/decoder，回 P0 重测；暂停架构分流。"
    else:
        dec["branch"] = ("A0 无 decoder 天花板 + A1b 不达标 → docs/24 §5 需要 B2（T-Patch）来在中/高/低于 π 之间分流；"
                         "B2 未跑，故本轮不定架构方向，下一步是 P2 B2 基线。")
    out["decision"] = dec

    with open(os.path.join(ROOT, "P0_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # 控制台摘要
    print("=" * 78)
    print("P0 归因包汇总")
    print("=" * 78)
    if out["a0"]:
        print(f"[A0] heldout roundtrip both={out['a0']['heldout_roundtrip_both']:.3f} "
              f"literal={out['a0']['literal_verdict']} counter_shape={out['a0']['counter_shape_acc']:.3f}")
        if out["a0"]["encoder_attribution"]:
            e = out["a0"]["encoder_attribution"]
            print(f"     encoder 归因: real enc-dec shape={e['real_enc_dec_counter_shape']:.3f} | "
                  f"decoder-only(gen)={e['b0_generated_decoder_only_counter_shape']:.3f} | "
                  f"gen->enc-dec={e['b0_generated_then_enc_dec_counter_shape']:.3f}")
    if out["r1"]:
        print(f"[R1'] partial/full pix_div={out['r1']['partial_over_full_ratio']:.1f}x "
              f"(>=50x={out['r1']['ratio_ge_50x']}); gen/recon sharp={out['r1']['gen_over_recon_sharpness']:.3f} "
              f"-> blur={out['r1']['blur_attributed_to']}")
    if out["a1a"]:
        print("[A1a] 各 cfg: B0_best vs best partial")
        for cfg, d in out["a1a"]["per_cfg"].items():
            print(f"     cfg={cfg:>3} in_bounds={d['in_bounds']} B0={d['b0_best_G2']:.3f} "
                  f"best_partial={d['best_partial_G2']:.3f}({d['best_partial_arm']}) "
                  f"partial>=B0:{d['partial_arms_ge_B0']}")
        print(f"     S4 需收窄(in-bounds)={out['a1a']['s4_needs_narrowing_in_bounds']}")
    if out["a1b"]:
        print(f"[A1b] B0 best single-prompt G2={out['a1b']['b0_best_single_prompt_G2']:.3f}; "
              f"effective partial arms={out['a1b']['effective_partial_arms']}")
        for arm, r in out["a1b"]["arms"].items():
            print(f"     {arm:14s} [{r['kind']:7s}] G1c={r['G1_compose']:.3f} G2c={r['G2_compose']:.3f}")
    print("-" * 78)
    print("decision:")
    for k, v in out["decision"].items():
        print(f"  {k}: {v}")
    print("=" * 78)
    print("JSON ->", os.path.join(ROOT, "P0_summary.json"))


if __name__ == "__main__":
    main()
