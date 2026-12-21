// engine/metal/src/nemochonk/nc_main.cpp - CLI & OpenAI HTTP server entry point for strata-nemochonk.

#include "nc_engine.h"
#include "nc_http.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace {

void usage() {
    std::fprintf(stderr,
        "Usage: strata-nemochonk --model <gguf> [options]\n"
        "  --context N          Max KV/Indexer context length (default: 131072)\n"
        "  --arena-gb X         SSD-streaming expert arena cap in GB (default: auto)\n"
        "  --prompt-chunk N     Prefill chunk size (default: 1024)\n"
        "  --spec N             Max suffix-draft tokens for lossless speculative verify (default: 0, max: 7)\n"
        "  --expert-mask PATH   Optional REAP mask file (28 x 512 bytes)\n"
        "  --expert-profile P   Load STRP expert profile for cold-start arena ranking\n"
        "  --dump-profile P     Dump cumulative STRP expert profile on exit/request\n"
        "  --pack-experts OUT   Pack 28 MoE layers into contiguous STRX v1 file and exit\n"
        "  --prompt TEXT        Single-turn CLI prompt (chat-formatted)\n"
        "  --tokens CSV         Raw comma-separated token IDs (parity testing)\n"
        "  --dump-tokens        Print tokenized prompt IDs and exit\n"
        "  -n, --max-tokens N   Max generated tokens (default: 256)\n"
        "  --temp F             Sampling temperature (default: 1.0, 0 = greedy)\n"
        "  --top-p F            Top-p nucleus sampling (default: 1.0)\n"
        "  --min-p F            Min-p relative probability filter (default: 0.005)\n"
        "  --seed N             RNG seed for CLI sampling (default: 42)\n"
        "  --host HOST          HTTP bind host (default: 127.0.0.1)\n"
        "  --port PORT          Start OpenAI-compatible HTTP server on PORT\n"
        "  --profile            Print per-run Metal & ExpertStream timing stats\n"
        "  --nfcheck            Abort on any NaN/Inf logit\n");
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
    nc::EngineOpts opts;
    std::string prompt, raw_tokens, pack_out, host = "127.0.0.1";
    int port = 0, max_new = 256;
    float temp = 1.0f, top_p = 1.0f, min_p = 0.005f;
    uint64_t seed = 42;
    bool dump_tokens = false;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a); std::exit(1); }
            return argv[++i];
        };
        if (!std::strcmp(a, "-m") || !std::strcmp(a, "--model")) opts.model_path = next();
        else if (!std::strcmp(a, "-c") || !std::strcmp(a, "--context")) opts.max_ctx = (uint32_t)std::atoi(next());
        else if (!std::strcmp(a, "--arena-gb")) opts.arena_gb = std::atof(next());
        else if (!std::strcmp(a, "--prompt-chunk")) opts.prompt_chunk = (uint32_t)std::atoi(next());
        else if (!std::strcmp(a, "--spec")) opts.spec_k = std::atoi(next());
        else if (!std::strcmp(a, "--expert-mask")) opts.mask_path = next();
        else if (!std::strcmp(a, "--expert-profile")) opts.profile_path = next();
        else if (!std::strcmp(a, "--dump-profile")) opts.dump_profile_path = next();
        else if (!std::strcmp(a, "--pack-experts")) pack_out = next();
        else if (!std::strcmp(a, "-p") || !std::strcmp(a, "--prompt")) prompt = next();
        else if (!std::strcmp(a, "--tokens")) raw_tokens = next();
        else if (!std::strcmp(a, "--dump-tokens")) dump_tokens = true;
        else if (!std::strcmp(a, "-n") || !std::strcmp(a, "--max-tokens")) max_new = std::atoi(next());
        else if (!std::strcmp(a, "--temp")) temp = (float)std::atof(next());
        else if (!std::strcmp(a, "--top-p")) top_p = (float)std::atof(next());
        else if (!std::strcmp(a, "--min-p")) min_p = (float)std::atof(next());
        else if (!std::strcmp(a, "--seed")) seed = (uint64_t)std::strtoull(next(), nullptr, 10);
        else if (!std::strcmp(a, "--host")) host = next();
        else if (!std::strcmp(a, "--port")) port = std::atoi(next());
        else if (!std::strcmp(a, "--profile")) opts.profile = true;
        else if (!std::strcmp(a, "--nfcheck")) opts.nfcheck = true;
        else if (!std::strcmp(a, "-h") || !std::strcmp(a, "--help")) { usage(); return 0; }
        else { std::fprintf(stderr, "unknown option: %s\n", a); usage(); return 1; }
    }
    if (opts.model_path.empty()) { usage(); return 1; }

    std::string err;
    if (!pack_out.empty()) {
        std::fprintf(stderr, "strata-nemochonk: packing contiguous STRX experts -> %s\n", pack_out.c_str());
        if (!nc::Engine::pack_experts_strx(opts.model_path, pack_out, err)) {
            std::fprintf(stderr, "pack failed: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "strata-nemochonk: STRX pack complete.\n");
        return 0;
    }

    nc::Engine eng;
    if (!eng.init(opts, err)) {
        std::fprintf(stderr, "strata-nemochonk init failed: %s\n", err.c_str());
        return 1;
    }

    if (port > 0) {
        return nc::serve_http(eng, host, port, "NemoChonk-Nano-95B-Metal", nc::ServeDefaults{temp, top_p, min_p});
    }

    std::vector<int32_t> ids;
    if (!raw_tokens.empty()) {
        ids = parse_csv_ids(raw_tokens);
    } else {
        ids = eng.tok().format_chat({{"user", prompt.empty() ? "Say hi." : prompt}}, true);
    }
    if (dump_tokens) {
        for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
        std::printf("\n");
        return 0;
    }

    nc::GenStats stats;
    auto on_tok = [&](int32_t id) -> bool {
        if (id == eng.tok().eos_id) return false;
        const std::string s = eng.tok().decode_token(id);
        std::fwrite(s.data(), 1, s.size(), stdout);
        std::fflush(stdout);
        return true;
    };
    const auto gen = eng.generate(ids, max_new, temp, top_p, min_p, seed, on_tok, stats, err);
    std::printf("\n[ Prompt: %d tok @ %.1f t/s (%.1f ms) | Generation: %d tok @ %.1f t/s (%.1f ms) ]\n",
        stats.prompt_tokens, stats.prefill_tok_s, stats.prompt_ms,
        stats.completion_tokens, stats.decode_tok_s, stats.decode_ms);
    if (!err.empty()) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
    if (opts.profile) eng.print_profile();
    if (!opts.dump_profile_path.empty()) eng.dump_profile(opts.dump_profile_path);
    (void)gen;
    return 0;
}
