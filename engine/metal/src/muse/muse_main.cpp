// engine/metal/src/muse/muse_main.cpp - CLI & OpenAI HTTP server entry point for strata-muse.

#include "muse_engine.h"
#include "muse_http.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace {

void usage() {
    std::fprintf(stderr,
        "Usage: strata-muse --model <gguf> [options]\n"
        "  --draft PATH            Optional DFlash-2 drafter GGUF (enables speculative decode)\n"
        "  --spec N                Max DFlash-2 draft tokens per round (default: 7 when --draft set)\n"
        "  -c, --context N         Max context length (default: 131072)\n"
        "  --kv-type f16|q4_1      Global KV cache type (default: q4_1; SWA-2048 is always FP16)\n"
        "  --prompt-chunk N        Prefill chunk size (default: 512)\n"
        "  --no-prefix-cache       Disable prefix KV reuse\n"
        "  -p, --prompt TEXT       Single-turn CLI prompt (ATEM chat-formatted)\n"
        "  --tokens CSV            Raw comma-separated token IDs (parity testing)\n"
        "  --dump-tokens           Print tokenized prompt IDs and exit\n"
        "  --dump-logits PATH      Write last-step logits as raw float32 binary and exit\n"
        "  --reasoning-effort E    low|medium|high|xhigh (default: xhigh)\n"
        "  -n, --max-tokens N      Max generated tokens (default: 256)\n"
        "  --temp F                Sampling temperature (default: 1.0, 0 = greedy)\n"
        "  --top-p F               Top-p nucleus sampling (default: 0.95)\n"
        "  --top-k N               Top-k sampling (default: 64, 0 = off)\n"
        "  --min-p F               Min-p relative probability filter (default: 0.0)\n"
        "  --seed N                RNG seed for CLI sampling (default: 42)\n"
        "  --host HOST             HTTP bind host (default: 127.0.0.1)\n"
        "  --port PORT             Start OpenAI-compatible HTTP server on PORT\n"
        "  --profile               Print per-run Metal timing stats\n");
}

std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    muse::EngineOpts opts;
    std::string prompt, raw_tokens, dump_logits_path, host = "127.0.0.1";
    std::string effort = "xhigh";
    int port = 0, max_new = 256, top_k = 64;
    float temp = 1.0f, top_p = 0.95f, min_p = 0.0f;
    uint64_t seed = 42;
    bool dump_tokens = false;
    bool dump_raw_ids = false;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a); std::exit(1); }
            return argv[++i];
        };
        if (!std::strcmp(a, "-m") || !std::strcmp(a, "--model")) opts.model_path = next();
        else if (!std::strcmp(a, "--draft")) opts.draft_path = next();
        else if (!std::strcmp(a, "--spec")) opts.spec_k = std::atoi(next());
        else if (!std::strcmp(a, "-c") || !std::strcmp(a, "--context")) opts.max_ctx = (uint32_t)std::atoi(next());
        else if (!std::strcmp(a, "--kv-type")) {
            const char* kt = next();
            if (!std::strcmp(kt, "f16") || !std::strcmp(kt, "fp16")) opts.kv_type = muse::KvType::F16;
            else if (!std::strcmp(kt, "q4_1") || !std::strcmp(kt, "q41")) opts.kv_type = muse::KvType::Q4_1;
            else { std::fprintf(stderr, "unknown --kv-type: %s\n", kt); return 1; }
        }
        else if (!std::strcmp(a, "--prompt-chunk")) opts.prompt_chunk = (uint32_t)std::atoi(next());
        else if (!std::strcmp(a, "--no-prefix-cache")) opts.no_prefix_cache = true;
        else if (!std::strcmp(a, "-p") || !std::strcmp(a, "--prompt")) prompt = next();
        else if (!std::strcmp(a, "--tokens")) raw_tokens = next();
        else if (!std::strcmp(a, "--dump-tokens")) dump_tokens = true;
        else if (!std::strcmp(a, "--dump-ids")) dump_raw_ids = true;
        else if (!std::strcmp(a, "--dump-logits")) dump_logits_path = next();
        else if (!std::strcmp(a, "--reasoning-effort")) effort = next();
        else if (!std::strcmp(a, "-n") || !std::strcmp(a, "--max-tokens")) max_new = std::atoi(next());
        else if (!std::strcmp(a, "--temp")) temp = (float)std::atof(next());
        else if (!std::strcmp(a, "--top-p")) top_p = (float)std::atof(next());
        else if (!std::strcmp(a, "--top-k")) top_k = std::atoi(next());
        else if (!std::strcmp(a, "--min-p")) min_p = (float)std::atof(next());
        else if (!std::strcmp(a, "--seed")) seed = (uint64_t)std::strtoull(next(), nullptr, 10);
        else if (!std::strcmp(a, "--host")) host = next();
        else if (!std::strcmp(a, "--port")) port = std::atoi(next());
        else if (!std::strcmp(a, "--profile")) opts.profile = true;
        else if (!std::strcmp(a, "-h") || !std::strcmp(a, "--help")) { usage(); return 0; }
        else { std::fprintf(stderr, "unknown option: %s\n", a); usage(); return 1; }
    }
    if (opts.model_path.empty()) { usage(); return 1; }

    std::string err;
    if (dump_tokens) {
        gguf::File f;
        if (!f.open(opts.model_path, err)) { std::fprintf(stderr, "open failed: %s\n", err.c_str()); return 1; }
        muse::MuseBpe bpe;
        if (!bpe.load(f, err)) { std::fprintf(stderr, "bpe failed: %s\n", err.c_str()); return 1; }
        const auto ids = raw_tokens.empty()
            ? bpe.format_chat({{"user", prompt.empty() ? "Say hi." : prompt}}, {}, effort, true)
            : bpe.encode(prompt, false, true);
        for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
        std::printf("\n");
        return 0;
    }

    muse::Engine eng;
    if (!eng.init(opts, err)) {
        std::fprintf(stderr, "strata-muse init failed: %s\n", err.c_str());
        return 1;
    }

    if (port > 0) {
        return muse::serve_http(eng, host, port, "Muse-Glimmer-1.5-30B-Metal",
                                muse::ServeDefaults{temp, top_p, top_k, min_p, effort});
    }

    std::vector<int32_t> ids;
    if (!raw_tokens.empty()) {
        ids = parse_csv_ids(raw_tokens);
    } else {
        ids = eng.tok().format_chat({{"user", prompt.empty() ? "Say hi." : prompt}}, {}, effort, true);
    }

    if (!dump_logits_path.empty()) {
        const float* logits = eng.forward(ids.data(), (uint32_t)ids.size(), 0u, true, false, false, err);
        if (!logits) { std::fprintf(stderr, "forward failed: %s\n", err.c_str()); return 1; }
        FILE* fp = std::fopen(dump_logits_path.c_str(), "wb");
        if (!fp) { std::fprintf(stderr, "cannot open %s\n", dump_logits_path.c_str()); return 1; }
        std::fwrite(logits, sizeof(float), eng.cfg().n_vocab, fp);
        std::fclose(fp);
        std::fprintf(stderr, "strata-muse: dumped %u logits -> %s\n", eng.cfg().n_vocab, dump_logits_path.c_str());
        return 0;
    }

    muse::GenStats stats;
    auto on_tok = [&](int32_t id) -> bool {
        if (eng.tok().is_stop_token(id)) return false;
        if (dump_raw_ids) {
            std::printf("%d,", id);
            std::fflush(stdout);
            return true;
        }
        const std::string s = eng.tok().decode_token(id);
        std::fwrite(s.data(), 1, s.size(), stdout);
        std::fflush(stdout);
        return true;
    };
    const auto gen = eng.generate(ids, max_new, temp, top_p, top_k, min_p, seed, on_tok, stats, err);
    if (dump_raw_ids) {
        std::printf("\nIDS:");
        for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? "," : "", gen[i]);
    }
    std::printf("\n[ Prompt: %d tok @ %.1f t/s (%.1f ms) | Generation: %d tok @ %.1f t/s (%.1f ms)",
        stats.prompt_tokens, stats.prefill_tok_s, stats.prompt_ms,
        stats.completion_tokens, stats.decode_tok_s, stats.decode_ms);
    if (stats.spec_rounds > 0) {
        std::printf(" | Spec: %llu/%llu (%.1f%%, mean len=%.2f)",
            (unsigned long long)stats.spec_accepted, (unsigned long long)stats.spec_drafted,
            stats.spec_drafted > 0 ? 100.0 * stats.spec_accepted / stats.spec_drafted : 0.0,
            stats.mean_accept_len);
    }
    std::printf(" ]\n");
    if (!err.empty()) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
    if (opts.profile) eng.print_profile();
    return 0;
}
