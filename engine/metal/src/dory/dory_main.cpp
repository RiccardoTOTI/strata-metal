// engine/metal/src/dory/dory_main.cpp - CLI & OpenAI HTTP server entry point for strata-dory.

#include "dory_engine.h"
#include "dory_http.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace {

void usage() {
    std::fprintf(stderr,
        "Usage: strata-dory --model <gguf> [options]\n"
        "  --context N             Max KV context length (default: 65536, max: 262144)\n"
        "  --loops N               Recurrent loop count 1..4 (default: GGUF metadata)\n"
        "  --kv-cache-mode MODE    per_loop or last_loop (default: GGUF metadata)\n"
        "  --prompt-chunk N        Prefill chunk size (default: 512)\n"
        "  --prompt TEXT           Single-turn CLI prompt (chat-formatted)\n"
        "  --raw-prompt TEXT       Tokenize TEXT directly without chat template\n"
        "  --tokens CSV            Raw comma-separated token IDs (parity testing)\n"
        "  --dump-tokens           Print tokenized prompt IDs and exit\n"
        "  --think on|off|medium   Enable/disable/efficient <think> block (default: on)\n"
        "  --reasoning-budget N    Soft cap on <think> tokens per round (-1 = off, 0 = no think)\n"
        "  --reasoning-budget-message TEXT  Graceful closing message injected before </think>\n"
        "  -n, --max-tokens N      Max generated tokens (default: 512)\n"
        "  --temp F                Sampling temperature (default: 1.0, 0 = greedy)\n"
        "  --top-p F               Top-p nucleus sampling (default: 0.95)\n"
        "  --top-k N               Top-k sampling (default: 0 = off)\n"
        "  --min-p F               Min-p filter (default: 0.0)\n"
        "  --seed N                RNG seed (default: 42)\n"
        "  --no-prefix-cache       Disable multi-turn prefix snapshot reuse\n"
        "                          (env: STRATA_DORY_CACHE_SNAPSHOTS=1..32, default 8)\n"
        "  --host HOST             HTTP bind host (default: 127.0.0.1)\n"
        "  --port PORT             Start OpenAI-compatible HTTP server on PORT\n"
        "  --profile               Print per-run Metal timing stats\n"
        "  --nfcheck               Abort on any NaN/Inf logit\n");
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
    dory::EngineOpts opts;
    std::string prompt, raw_prompt, raw_tokens, host = "127.0.0.1";
    int port = 0, max_new = 512, top_k = 0;
    float temp = 1.0f, top_p = 0.95f, min_p = 0.0f;
    uint64_t seed = 42;
    bool dump_tokens = false;
    bool enable_thinking = true;
    bool medium_effort = false;
    int reasoning_budget = -1;
    std::string reasoning_budget_msg = "\n\nOkay, I have thought enough. Time to respond.\n";

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a); std::exit(1); }
            return argv[++i];
        };
        if (!std::strcmp(a, "-m") || !std::strcmp(a, "--model")) opts.model_path = next();
        else if (!std::strcmp(a, "-c") || !std::strcmp(a, "--context")) opts.max_ctx = (uint32_t)std::atoi(next());
        else if (!std::strcmp(a, "--loops")) opts.n_loops = (uint32_t)std::atoi(next());
        else if (!std::strcmp(a, "--kv-cache-mode")) {
            const char* m = next();
            if (!std::strcmp(m, "per_loop")) opts.kv_cache_mode = 0;
            else if (!std::strcmp(m, "last_loop")) opts.kv_cache_mode = 1;
            else { std::fprintf(stderr, "unknown --kv-cache-mode: %s\n", m); return 1; }
        }
        else if (!std::strcmp(a, "--prompt-chunk")) opts.prompt_chunk = (uint32_t)std::atoi(next());
        else if (!std::strcmp(a, "-p") || !std::strcmp(a, "--prompt")) prompt = next();
        else if (!std::strcmp(a, "--raw-prompt")) raw_prompt = next();
        else if (!std::strcmp(a, "--tokens")) raw_tokens = next();
        else if (!std::strcmp(a, "--dump-tokens")) dump_tokens = true;
        else if (!std::strcmp(a, "--think")) {
            const char* v = next();
            if (!std::strcmp(v, "off") || !std::strcmp(v, "0") || !std::strcmp(v, "false")) {
                enable_thinking = false;
                medium_effort = false;
            } else if (!std::strcmp(v, "medium") || !std::strcmp(v, "low")) {
                enable_thinking = true;
                medium_effort = true;
            } else {
                enable_thinking = true;
                medium_effort = false;
            }
        }
        else if (!std::strcmp(a, "--reasoning-budget")) reasoning_budget = std::atoi(next());
        else if (!std::strcmp(a, "--reasoning-budget-message")) reasoning_budget_msg = next();
        else if (!std::strcmp(a, "-n") || !std::strcmp(a, "--max-tokens")) max_new = std::atoi(next());
        else if (!std::strcmp(a, "--temp")) temp = (float)std::atof(next());
        else if (!std::strcmp(a, "--top-p")) top_p = (float)std::atof(next());
        else if (!std::strcmp(a, "--top-k")) top_k = std::atoi(next());
        else if (!std::strcmp(a, "--min-p")) min_p = (float)std::atof(next());
        else if (!std::strcmp(a, "--seed")) seed = (uint64_t)std::strtoull(next(), nullptr, 10);
        else if (!std::strcmp(a, "--no-prefix-cache")) opts.no_prefix_cache = true;
        else if (!std::strcmp(a, "--host")) host = next();
        else if (!std::strcmp(a, "--port")) port = std::atoi(next());
        else if (!std::strcmp(a, "--profile")) opts.profile = true;
        else if (!std::strcmp(a, "--nfcheck")) opts.nfcheck = true;
        else if (!std::strcmp(a, "-h") || !std::strcmp(a, "--help")) { usage(); return 0; }
        else { std::fprintf(stderr, "unknown option: %s\n", a); usage(); return 1; }
    }
    if (opts.model_path.empty()) { usage(); return 1; }

    // Fast path for --dump-tokens without initializing Metal GPU
    if (dump_tokens) {
        gguf::File gf;
        dory::DoryBpe tok;
        std::string err;
        if (!gf.open(opts.model_path, err) || !tok.load(gf, err)) {
            std::fprintf(stderr, "strata-dory: %s\n", err.c_str());
            return 1;
        }
        std::vector<int32_t> ids;
        if (!raw_prompt.empty()) ids = tok.encode(raw_prompt, true);
        else ids = tok.format_chat({{"user", prompt.empty() ? "Say hi." : prompt}}, true, {}, enable_thinking);
        for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
        std::printf("\n");
        return 0;
    }

    std::string err;
    dory::Engine eng;
    if (!eng.init(opts, err)) {
        std::fprintf(stderr, "strata-dory init failed: %s\n", err.c_str());
        return 1;
    }

    if (port > 0) {
        return dory::serve_http(eng, host, port, "Dory2.0-4B-Q8_0-Metal",
                                dory::ServeDefaults{temp, top_p, top_k, min_p, enable_thinking,
                                                    medium_effort, reasoning_budget, reasoning_budget_msg});
    }

    std::vector<int32_t> ids;
    if (!raw_tokens.empty()) ids = parse_csv_ids(raw_tokens);
    else if (!raw_prompt.empty()) ids = eng.tok().encode(raw_prompt, true);
    else ids = eng.tok().format_chat({{"user", prompt.empty() ? "Say hi." : prompt}}, true, {},
                                     enable_thinking && reasoning_budget != 0, medium_effort);

    dory::GenStats stats;
    auto on_tok = [&](int32_t id) -> bool {
        if (eng.tok().is_stop_token(id)) return false;
        const std::string s = eng.tok().decode_token(id);
        std::fwrite(s.data(), 1, s.size(), stdout);
        std::fflush(stdout);
        return true;
    };
    const auto gen = eng.generate(ids, max_new, temp, top_p, top_k, min_p, seed, on_tok, stats, err,
                                  0, {}, reasoning_budget, reasoning_budget_msg);
    std::printf("\n[ k=%d | Prompt: %d tok @ %.1f t/s (%.1f ms) | Generation: %d tok @ %.1f t/s (%.1f ms) ]\n",
        stats.n_loops, stats.prompt_tokens, stats.prefill_tok_s, stats.prompt_ms,
        stats.completion_tokens, stats.decode_tok_s, stats.decode_ms);
    if (!err.empty()) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
    if (opts.profile) eng.print_profile();
    (void)gen;
    return 0;
}
