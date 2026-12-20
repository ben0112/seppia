#include "kernels/dense/dense.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/moe.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>

namespace {

using namespace seppia;

struct GpuProfile {
    const char* name = "";
    gpu::Facts facts{};
    gpu::Paths paths{};
};

std::array<GpuProfile, 5> make_gpu_profiles(int smem_optin_bytes = 101376) noexcept {
    GpuProfile sm86{};
    sm86.name = "sm_86";
    sm86.facts.cc_major = 8;
    sm86.facts.cc_minor = 6;
    sm86.facts.sms = 82;
    sm86.facts.smem_block_optin_bytes = smem_optin_bytes;
    sm86.facts.has_l2_evict_first = true;
    sm86.paths.l2_hints = gpu::L2HintMode::evict_first;

    GpuProfile sm89{};
    sm89.name = "sm_89";
    sm89.facts.cc_major = 8;
    sm89.facts.cc_minor = 9;
    sm89.facts.sms = 128;
    sm89.facts.smem_block_optin_bytes = smem_optin_bytes;
    sm89.facts.has_fp8 = true;
    sm89.facts.has_l2_evict_first = true;
    sm89.paths.l2_hints = gpu::L2HintMode::evict_first;

    GpuProfile sm120{};
    sm120.name = "sm_120";
    sm120.facts.cc_major = 12;
    sm120.facts.cc_minor = 0;
    sm120.facts.sms = 170;
    sm120.facts.smem_block_optin_bytes = smem_optin_bytes;
    sm120.facts.has_fp8 = true;
    sm120.facts.has_pdl = true;
    sm120.facts.has_l2_evict_first = true;
    sm120.paths.l2_hints = gpu::L2HintMode::evict_first;
    sm120.paths.pdl = gpu::PdlMode::on;

    GpuProfile sm120a_5090 = sm120;
    sm120a_5090.name = "sm_120a_5090";
    sm120a_5090.facts.has_block_scaled_mma = true;
    sm120a_5090.paths.dense_mma = gpu::DenseMmaPath::block_scaled_120a;
    sm120a_5090.paths.moe_mma = gpu::MoeMmaPath::block_scaled_120a;

    GpuProfile sm120a_pro6000 = sm120a_5090;
    sm120a_pro6000.name = "sm_120a_pro6000";
    sm120a_pro6000.facts.sms = 188;

    return {sm86, sm89, sm120, sm120a_5090, sm120a_pro6000};
}

constexpr int linear_tier_rank(nn::LinearPath p) noexcept {
    switch (p) {
        case nn::LinearPath::bf16_dequant:    return 0;
        case nn::LinearPath::small_gemm_q8:   return 1;
        case nn::LinearPath::w8a8:            return 1;
        case nn::LinearPath::q8_tc:           return 1;
        case nn::LinearPath::fp8_dequant:     return 2;
        case nn::LinearPath::native_wide:     return 2;
        case nn::LinearPath::gemv:            return 2;
        case nn::LinearPath::fp8_a16:         return 2;
        case nn::LinearPath::native_fp8:      return 2;
        case nn::LinearPath::bf16_row1:       return 2;
        case nn::LinearPath::mx_mma:          return 3;
        case nn::LinearPath::block_gemm_120a: return 3;
        case nn::LinearPath::mxfp8_lt:        return 3;
    }
    return -1;
}

constexpr int moe_tier_rank(nn::PrefillGemmKind k) noexcept {
    switch (k) {
        case nn::PrefillGemmKind::bf16:       return 0;
        case nn::PrefillGemmKind::int8:       return 1;
        case nn::PrefillGemmKind::q8:         return 2;
        case nn::PrefillGemmKind::fp8:        return 3;
        case nn::PrefillGemmKind::mxfp8_120a: return 4;
        case nn::PrefillGemmKind::mxfp4_120a: return 4;
        case nn::PrefillGemmKind::nvfp4:      return 4;
    }
    return -1;
}

constexpr int mlp_tier_rank(nn::SplitMlpPath p) noexcept {
    switch (p) {
        case nn::SplitMlpPath::separate_linear_swiglu: return 0;
        case nn::SplitMlpPath::fused_mx_mma_pair:      return 1;
    }
    return -1;
}

constexpr int head_tier_rank(nn::HeadPath p) noexcept {
    switch (p) {
        case nn::HeadPath::bf16_dequant:        return 0;
        case nn::HeadPath::gemv_strip:          return 1;
        case nn::HeadPath::small_gemm_q8_strip: return 2;
        case nn::HeadPath::gemv:                return 3;
        case nn::HeadPath::head_gemv:           return 3;
        case nn::HeadPath::fp8_a16:             return 3;
        case nn::HeadPath::exl3_gemv:           return 3;
        case nn::HeadPath::mx_mma:              return 4;
        case nn::HeadPath::block_gemm_120a:     return 4;
        case nn::HeadPath::mxfp8_lt:            return 4;
    }
    return -1;
}

struct DummyBuffers {
    alignas(64) std::byte data[64]{};
    alignas(64) std::byte scales[64]{};
    alignas(64) std::byte zeros[64]{};
    alignas(64) std::byte swizzled[64]{};
};

weights::Dense make_dense_weight(const DummyBuffers& buf, weights::DenseFormat fmt,
                                 weights::DenseLayout layout, int rows, int cols,
                                 bool split_q8_scales = false) noexcept {
    weights::Dense w{};
    w.data = buf.data;
    w.rows = rows;
    w.cols = cols;
    w.format = fmt;
    w.layout = layout;
    if (layout == weights::DenseLayout::s8tc_16x32) return w;
    switch (fmt) {
        case weights::DenseFormat::fp8:
        case weights::DenseFormat::int8:
        case weights::DenseFormat::fp8_block:
        case weights::DenseFormat::nvfp4:
            w.scales = buf.scales;
            break;
        case weights::DenseFormat::int4:
            w.scales = buf.scales;
            w.group_elems = 128;
            break;
        case weights::DenseFormat::mxfp8:
            w.scales = buf.scales;
            w.swizzled_scales = buf.swizzled;
            break;
        case weights::DenseFormat::mxfp8_block32:
            w.scales = buf.scales;
            break;
        case weights::DenseFormat::exl3:
            w.scales = buf.scales;
            w.zeros = buf.zeros;
            w.group_elems = 128;
            w.exl3_bits = 4;
            w.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
            break;
        case weights::DenseFormat::q8_0:
            if (split_q8_scales) w.scales = buf.scales;
            break;
        default:
            break;
    }
    return w;
}

constexpr std::array<int, 16> k_ms{
    1, 2, 4, 8, 9, 12, 15, 16, 32, 48, 56, 63, 64, 96, 128, 2048};

constexpr std::array<std::pair<int, int>, 4> k_dense_shapes{{
    {2048, 2048},
    {4096, 4096},
    {24576, 4096},
    {151936, 4096},
}};

constexpr std::array<weights::DenseFormat, 20> k_dense_formats{
    weights::DenseFormat::bf16,
    weights::DenseFormat::fp8,
    weights::DenseFormat::int8,
    weights::DenseFormat::int4,
    weights::DenseFormat::q4_0,
    weights::DenseFormat::q5_0,
    weights::DenseFormat::q8_0,
    weights::DenseFormat::q2_k,
    weights::DenseFormat::q3_k,
    weights::DenseFormat::q4_k,
    weights::DenseFormat::q5_k,
    weights::DenseFormat::q6_k,
    weights::DenseFormat::iq4_nl,
    weights::DenseFormat::iq4_xs,
    weights::DenseFormat::mxfp4,
    weights::DenseFormat::exl3,
    weights::DenseFormat::mxfp8,
    weights::DenseFormat::mxfp8_block32,
    weights::DenseFormat::nvfp4,
    weights::DenseFormat::fp8_block,
};

constexpr bool is_row_dequant_prefill_fmt(weights::DenseFormat fmt) noexcept {
    switch (fmt) {
        case weights::DenseFormat::q4_0:
        case weights::DenseFormat::q5_0:
        case weights::DenseFormat::q8_0:
        case weights::DenseFormat::q2_k:
        case weights::DenseFormat::q3_k:
        case weights::DenseFormat::q4_k:
        case weights::DenseFormat::q5_k:
        case weights::DenseFormat::q6_k:
        case weights::DenseFormat::iq4_nl:
        case weights::DenseFormat::iq4_xs:
        case weights::DenseFormat::mxfp4:
        case weights::DenseFormat::int4:
        case weights::DenseFormat::exl3:
            return true;
        default:
            return false;
    }
}

void test_sm120a_image_guard() {
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(86));
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(89));
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(90));
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(130));
#if defined(SEPPIA_HAS_SM120F)
    SEPPIA_TEST_CHECK(gpu::has_sm120a_image(120));
    SEPPIA_TEST_CHECK(gpu::has_sm120a_image(121));
#elif defined(SEPPIA_HAS_SM120A)
#if defined(SEPPIA_HAS_SM120A_ARCH)
    SEPPIA_TEST_CHECK(gpu::has_sm120a_image(120));
#else
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(120));
#endif
#if defined(SEPPIA_HAS_SM121A_ARCH)
    SEPPIA_TEST_CHECK(gpu::has_sm120a_image(121));
#else
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(121));
#endif
#else
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(120));
    SEPPIA_TEST_CHECK(!gpu::has_sm120a_image(121));
#endif
}

void test_linear_dispatch_matrix() {
    const DummyBuffers buf{};
    const auto profiles = make_gpu_profiles();

    auto check_weight = [&](const weights::Dense& w, const char* tag) {
        for (int m : k_ms) {
            std::array<nn::LinearPath, 5> chosen{};
            for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                chosen[gi] = nn::pick_linear_path(w, m, profiles[gi].facts, profiles[gi].paths,
                                                  true, nullptr, true);
            }

            for (std::size_t i = 0; i < profiles.size(); ++i) {
                for (std::size_t j = i + 1; j < profiles.size(); ++j) {
                    const int ri = linear_tier_rank(chosen[i]);
                    const int rj = linear_tier_rank(chosen[j]);
                    if (rj < ri) {
                        std::cerr << "LINEAR MONOTONICITY VIOLATION: " << tag
                                  << " shape=(" << w.rows << "," << w.cols << ") m=" << m
                                  << " " << profiles[i].name << " rank=" << ri << " ("
                                  << static_cast<int>(chosen[i]) << ") > " << profiles[j].name
                                  << " rank=" << rj << " (" << static_cast<int>(chosen[j]) << ")\n";
                        SEPPIA_TEST_CHECK(rj >= ri);
                    }
                }
            }

            gpu::Paths aggressive = profiles[2].paths;
            aggressive.dense_mma = gpu::DenseMmaPath::block_scaled_120a;
            const nn::LinearPath plain120 =
                nn::pick_linear_path(w, m, profiles[2].facts, aggressive, true, nullptr, true);
            SEPPIA_TEST_CHECK(plain120 != nn::LinearPath::block_gemm_120a);
            SEPPIA_TEST_CHECK(plain120 != nn::LinearPath::mxfp8_lt);

            if (m <= kernels::dense::k_max_decode_m) {
                for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                    SEPPIA_TEST_CHECK(chosen[gi] != nn::LinearPath::bf16_dequant);
                }
            }

            if (m >= 9 && m <= 16) {
                if (w.format == weights::DenseFormat::bf16 ||
                    w.format == weights::DenseFormat::int8 ||
                    w.format == weights::DenseFormat::fp8 ||
                    w.layout == weights::DenseLayout::s8tc_16x32) {
                    for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                        SEPPIA_TEST_CHECK(chosen[gi] != nn::LinearPath::bf16_dequant);
                    }
                }
#ifdef SEPPIA_HAS_SM120A
                if (w.format == weights::DenseFormat::nvfp4 ||
                    w.format == weights::DenseFormat::mxfp8 ||
                    w.format == weights::DenseFormat::mxfp8_block32 ||
                    w.format == weights::DenseFormat::fp8_block) {
                    SEPPIA_TEST_CHECK(chosen[3] != nn::LinearPath::bf16_dequant);
                    SEPPIA_TEST_CHECK(chosen[4] != nn::LinearPath::bf16_dequant);
                }
#endif
            }

            if (w.format == weights::DenseFormat::q8_0 &&
                w.layout == weights::DenseLayout::row_major && m >= 49 && m <= 63) {
                for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                    SEPPIA_TEST_EQ(chosen[gi], nn::LinearPath::q8_tc);
                }
            }

            if (m >= 64) {
                if (w.format == weights::DenseFormat::fp8 || is_row_dequant_prefill_fmt(w.format)) {
                    for (std::size_t gi = 1; gi < profiles.size(); ++gi) {
                        SEPPIA_TEST_CHECK(chosen[gi] != nn::LinearPath::bf16_dequant);
                    }
                }
                if (w.format == weights::DenseFormat::q8_0 &&
                    w.layout == weights::DenseLayout::row_major) {
                    SEPPIA_TEST_EQ(chosen[0], nn::LinearPath::q8_tc);
                }
                if (m >= 128 &&
                    (w.format == weights::DenseFormat::int8 ||
                     is_row_dequant_prefill_fmt(w.format))) {
                    SEPPIA_TEST_CHECK(chosen[0] != nn::LinearPath::bf16_dequant);
                }
#ifdef SEPPIA_HAS_SM120A
                if (w.format == weights::DenseFormat::nvfp4 ||
                    w.format == weights::DenseFormat::mxfp8 ||
                    w.format == weights::DenseFormat::mxfp8_block32 ||
                    w.format == weights::DenseFormat::fp8_block) {
                    SEPPIA_TEST_CHECK(chosen[3] != nn::LinearPath::bf16_dequant);
                    SEPPIA_TEST_CHECK(chosen[4] != nn::LinearPath::bf16_dequant);
                }
#endif
            }
        }
    };

    for (weights::DenseFormat fmt : k_dense_formats) {
        const std::string fmt_name(weights::name_of(fmt));
        for (const auto& [rows, cols] : k_dense_shapes) {
            check_weight(make_dense_weight(buf, fmt, weights::DenseLayout::row_major, rows, cols),
                         (fmt_name + "/row_major").c_str());
            if (fmt == weights::DenseFormat::q8_0) {
                check_weight(
                    make_dense_weight(buf, fmt, weights::DenseLayout::row_major, rows, cols, true),
                    "q8_0/row_major_split");
            }
            if (kernels::dense::s8tc_supports_format(fmt)) {
                check_weight(
                    make_dense_weight(buf, fmt, weights::DenseLayout::s8tc_16x32, rows, cols),
                    (fmt_name + "/s8tc_16x32").c_str());
            }
        }
    }
}

void test_moe_prefill_dispatch_matrix() {
    constexpr std::array<weights::ExpertFormat, 15> k_moe_formats{
        weights::ExpertFormat::nvfp4,
        weights::ExpertFormat::mxfp4,
        weights::ExpertFormat::mxfp8,
        weights::ExpertFormat::mxfp8_block32,
        weights::ExpertFormat::fp8_block,
        weights::ExpertFormat::bf16,
        weights::ExpertFormat::fp8,
        weights::ExpertFormat::int8,
        weights::ExpertFormat::q8_0,
        weights::ExpertFormat::q3_k,
        weights::ExpertFormat::q4_k,
        weights::ExpertFormat::q5_k,
        weights::ExpertFormat::q6_k,
        weights::ExpertFormat::iq4_nl,
        weights::ExpertFormat::iq4_xs,
    };

    struct LayoutAct {
        weights::GateUpLayout layout;
        kernels::moe::MoeAct act;
        const char* name;
    };
    constexpr std::array<LayoutAct, 3> k_layouts{{
        {weights::GateUpLayout::interleaved, kernels::moe::MoeAct::swiglu, "interleaved"},
        {weights::GateUpLayout::split, kernels::moe::MoeAct::swiglu, "split"},
        {weights::GateUpLayout::nongated, kernels::moe::MoeAct::squared_relu_tanh, "nongated"},
    }};

    constexpr std::array<std::pair<int, int>, 3> k_moe_shapes{{
        {2048, 2048},
        {4096, 1536},
        {2304, 768},
    }};

    for (int smem_optin : {101376, 49152}) {
        const auto profiles = make_gpu_profiles(smem_optin);
        for (weights::ExpertFormat fmt : k_moe_formats) {
            const std::string fmt_name(weights::name_of(fmt));
            for (const auto& la : k_layouts) {
                for (const auto& [hidden, inter] : k_moe_shapes) {
                    kernels::moe::Shape shape{};
                    shape.hidden = hidden;
                    shape.inter = inter;
                    shape.experts = 128;
                    shape.top_k = 8;
                    shape.act = la.act;

                    for (bool is_gate_up : {true, false}) {
                        for (int tokens : k_ms) {
                            std::array<nn::PrefillGemmKind, 5> chosen{};
                            for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                                const auto pol =
                                    nn::moe_policy(profiles[gi].facts, profiles[gi].paths);
                                chosen[gi] = nn::pick_moe_prefill_gemm(
                                    fmt, la.layout, is_gate_up, tokens, pol, shape, false);
                            }

                            for (std::size_t i = 0; i < profiles.size(); ++i) {
                                for (std::size_t j = i + 1; j < profiles.size(); ++j) {
                                    const int ri = moe_tier_rank(chosen[i]);
                                    const int rj = moe_tier_rank(chosen[j]);
                                    if (rj < ri) {
                                        std::cerr << "MOE MONOTONICITY VIOLATION: " << fmt_name
                                                  << "/" << la.name
                                                  << (is_gate_up ? "/up" : "/down")
                                                  << " shape=(" << hidden << "," << inter
                                                  << ") smem=" << smem_optin
                                                  << " tokens=" << tokens << " "
                                                  << profiles[i].name << " rank=" << ri << " ("
                                                  << static_cast<int>(chosen[i]) << ") > "
                                                  << profiles[j].name << " rank=" << rj << " ("
                                                  << static_cast<int>(chosen[j]) << ")\n";
                                        SEPPIA_TEST_CHECK(rj >= ri);
                                    }
                                }
                            }

                            gpu::Paths aggressive = profiles[2].paths;
                            aggressive.moe_mma = gpu::MoeMmaPath::block_scaled_120a;
                            const auto plain_pol = nn::moe_policy(profiles[2].facts, aggressive);
                            const nn::PrefillGemmKind plain120 = nn::pick_moe_prefill_gemm(
                                fmt, la.layout, is_gate_up, tokens, plain_pol, shape, false);
                            SEPPIA_TEST_CHECK(plain120 != nn::PrefillGemmKind::nvfp4);
                            SEPPIA_TEST_CHECK(plain120 != nn::PrefillGemmKind::mxfp4_120a);
                            SEPPIA_TEST_CHECK(plain120 != nn::PrefillGemmKind::mxfp8_120a);

                            if (smem_optin == 101376 &&
                                la.layout == weights::GateUpLayout::interleaved &&
                                (fmt == weights::ExpertFormat::nvfp4 ||
                                 (fmt == weights::ExpertFormat::mxfp8 &&
                                  (is_gate_up ? hidden : inter) <= 2304))) {
                                for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                                    SEPPIA_TEST_CHECK(chosen[gi] != nn::PrefillGemmKind::bf16);
                                }
                            }
                            if (smem_optin == 101376 && fmt == weights::ExpertFormat::mxfp4 &&
                                (hidden % 128) == 0 && (inter % 128) == 0) {
                                for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                                    SEPPIA_TEST_CHECK(chosen[gi] != nn::PrefillGemmKind::bf16);
                                }
                            }
                            if (smem_optin == 101376 &&
                                la.layout == weights::GateUpLayout::split &&
                                fmt == weights::ExpertFormat::fp8_block) {
                                for (std::size_t gi = 1; gi < profiles.size(); ++gi) {
                                    SEPPIA_TEST_CHECK(chosen[gi] != nn::PrefillGemmKind::bf16);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void test_split_mlp_dispatch_matrix() {
    const DummyBuffers buf{};
    const auto profiles = make_gpu_profiles();

    constexpr std::array<weights::DenseFormat, 9> k_mlp_formats{
        weights::DenseFormat::nvfp4,
        weights::DenseFormat::mxfp8,
        weights::DenseFormat::mxfp8_block32,
        weights::DenseFormat::fp8_block,
        weights::DenseFormat::bf16,
        weights::DenseFormat::fp8,
        weights::DenseFormat::int8,
        weights::DenseFormat::q8_0,
        weights::DenseFormat::q4_k,
    };

    constexpr std::array<std::pair<int, int>, 3> k_mlp_shapes{{
        {2048, 2048},
        {4096, 4096},
        {24576, 4096},
    }};

    for (weights::DenseFormat fmt : k_mlp_formats) {
        const std::string fmt_name(weights::name_of(fmt));
        for (const auto& [hidden, in_cols] : k_mlp_shapes) {
            nn::Mlp mlp{};
            mlp.fc1.w = make_dense_weight(buf, fmt, weights::DenseLayout::row_major, hidden, in_cols);
            mlp.up.w = make_dense_weight(buf, fmt, weights::DenseLayout::row_major, hidden, in_cols);
            mlp.fc2.w = make_dense_weight(buf, fmt, weights::DenseLayout::row_major, in_cols, hidden);
            mlp.act = nn::Activation::swiglu;

            for (int m : k_ms) {
                std::array<nn::SplitMlpPath, 5> chosen{};
                for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                    chosen[gi] =
                        nn::pick_split_mlp_path(mlp, m, profiles[gi].facts, profiles[gi].paths);
                }

                for (std::size_t i = 0; i < profiles.size(); ++i) {
                    for (std::size_t j = i + 1; j < profiles.size(); ++j) {
                        const int ri = mlp_tier_rank(chosen[i]);
                        const int rj = mlp_tier_rank(chosen[j]);
                        if (rj < ri) {
                            std::cerr << "MLP MONOTONICITY VIOLATION: " << fmt_name
                                      << " shape=(" << hidden << "," << in_cols << ") m=" << m
                                      << " " << profiles[i].name << " rank=" << ri << " > "
                                      << profiles[j].name << " rank=" << rj << "\n";
                            SEPPIA_TEST_CHECK(rj >= ri);
                        }
                    }
                }

                if (fmt == weights::DenseFormat::nvfp4 && m >= 1 &&
                    m <= kernels::dense::k_max_decode_m) {
                    for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                        SEPPIA_TEST_EQ(chosen[gi], nn::SplitMlpPath::fused_mx_mma_pair);
                    }
                }
            }
        }
    }
}

void test_head_dispatch_matrix() {
    const DummyBuffers buf{};
    const auto profiles = make_gpu_profiles();

    constexpr std::array<weights::DenseFormat, 13> k_head_formats{
        weights::DenseFormat::bf16,
        weights::DenseFormat::fp8,
        weights::DenseFormat::int8,
        weights::DenseFormat::nvfp4,
        weights::DenseFormat::mxfp8,
        weights::DenseFormat::mxfp8_block32,
        weights::DenseFormat::fp8_block,
        weights::DenseFormat::q4_0,
        weights::DenseFormat::q8_0,
        weights::DenseFormat::q4_k,
        weights::DenseFormat::q6_k,
        weights::DenseFormat::mxfp4,
        weights::DenseFormat::exl3,
    };

    constexpr std::array<std::pair<int, int>, 2> k_head_shapes{{
        {151936, 4096},
        {151936, 2304},
    }};

    for (weights::DenseFormat fmt : k_head_formats) {
        const std::string fmt_name(weights::name_of(fmt));
        for (const auto& [vocab, cols] : k_head_shapes) {
            if (fmt == weights::DenseFormat::exl3 && (vocab % 128 != 0 || cols % 128 != 0)) {
                continue;
            }
            const auto w =
                make_dense_weight(buf, fmt, weights::DenseLayout::row_major, vocab, cols);
            for (int m : k_ms) {
                std::array<nn::HeadPath, 5> chosen{};
                for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                    chosen[gi] =
                        nn::pick_head_path(w, m, profiles[gi].facts, profiles[gi].paths, true);
                }

                for (std::size_t i = 0; i < profiles.size(); ++i) {
                    for (std::size_t j = i + 1; j < profiles.size(); ++j) {
                        const int ri = head_tier_rank(chosen[i]);
                        const int rj = head_tier_rank(chosen[j]);
                        if (rj < ri) {
                            std::cerr << "HEAD MONOTONICITY VIOLATION: " << fmt_name
                                      << " shape=(" << vocab << "," << cols << ") m=" << m
                                      << " " << profiles[i].name << " rank=" << ri << " > "
                                      << profiles[j].name << " rank=" << rj << "\n";
                            SEPPIA_TEST_CHECK(rj >= ri);
                        }
                    }
                }

                gpu::Paths aggressive = profiles[2].paths;
                aggressive.dense_mma = gpu::DenseMmaPath::block_scaled_120a;
                const nn::HeadPath plain120 =
                    nn::pick_head_path(w, m, profiles[2].facts, aggressive, true);
                SEPPIA_TEST_CHECK(plain120 != nn::HeadPath::block_gemm_120a);
                SEPPIA_TEST_CHECK(plain120 != nn::HeadPath::mxfp8_lt);

                if (m <= kernels::dense::k_max_decode_m) {
                    for (std::size_t gi = 0; gi < profiles.size(); ++gi) {
                        SEPPIA_TEST_CHECK(chosen[gi] != nn::HeadPath::bf16_dequant);
                    }
                }
            }
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("dispatch_matrix", [] {
        test_sm120a_image_guard();
        test_linear_dispatch_matrix();
        test_moe_prefill_dispatch_matrix();
        test_split_mlp_dispatch_matrix();
        test_head_dispatch_matrix();
    });
}
