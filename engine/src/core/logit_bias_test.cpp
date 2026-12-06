#include "strata/core/logit_bias.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

int main() {
    std::vector<float> b;
    std::string err;
    auto check = [](bool ok) { if (!ok) { std::fprintf(stderr, "logit_bias parser regression\n"); std::exit(1); } };
    check(strata::core::parse_logit_bias("0:-100,2:1.25,3:-0.5", 4, b, err));
    check(b.size() == 4 && std::isinf(b[0]) && b[0] < 0 && b[1] == 0 && b[2] == 1.25f && b[3] == -0.5f);
    for (const char* text : {"", "0:", "0:NaN", "0:inf", "0:-101", "0:101", "4:0", "-1:0", "x:1",
                            "0:1,", "0:1,0:2", "0:1x", "0:-100,1:-100,2:-100,3:-100", "999999999999999999999:0"}) {
        check(!strata::core::parse_logit_bias(text, 4, b, err));
        check(b.empty());
    }
    std::string large;
    for (int i = 0; i < 103215; ++i) { if (i) large += ','; large += std::to_string(i) + ":-100"; }
    check(strata::core::parse_logit_bias(large, 248320, b, err));
    check(std::isinf(b[103214]) && b[103215] == 0 && b.size() == 248320);

    // ---- QuantLab (12/06) the script guard ----
    using strata::core::ScriptGuard;
    ScriptGuard g;
    check(strata::core::parse_script_guard("1:0:3:32:3", g, err));
    check(g.need == 1 && g.spare == 0 && g.bias == 3.0f && g.window == 32 && g.release == 3 && g.on());
    check(strata::core::parse_script_guard("5:2:0.5:0:0", g, err));
    check(g.need == 5 && g.spare == 2 && g.bias == 0.5f && g.window == 0 && g.release == 0 && g.on());
    check(strata::core::parse_script_guard("255:255:100:4096:4096", g, err));
    for (const char* text : {"", "1", "1:0", "1:0:3", "1:0:3:32", "1:0:3:32:3:1", "0:0:3:32:3", "256:0:3:32:3", "1:256:3:32:3",
                            "1:0:0:32:3", "1:0:-3:32:3", "1:0:nan:32:3", "1:0:inf:32:3", "1:0:101:32:3", "1:0:3:4097:3",
                            "1:0:3:32:4097", "1:0:3:32:3x", " 1:0:3:32:3", "1:0:3:-1:3", "+1:0:3:32:3", "1::3:32:3", "a:0:3:32:3"}) {
        check(!strata::core::parse_script_guard(text, g, err));
        check(!g.on());
    }

    // a table of 8 tokens: bit 0 = class "A", bit 1 = "B", bit 2 = "C"; 0xFF = says nothing
    //                      id:  0     1     2     3     4     5     6     7
    const uint8_t cls[8] = {0xFF, 0x01, 0x02, 0x04, 0x03, 0x06, 0x07, 0xFF};
    check(strata::core::parse_script_guard("1:0:3:4:2", g, err));   // keep the reply in A: lowers 2 (B), 3 (C), 5 (B|C)
    check(!strata::core::guard_token(cls, 0, 8, g) && !strata::core::guard_token(cls, 1, 8, g) && strata::core::guard_token(cls, 2, 8, g) &&
          strata::core::guard_token(cls, 3, 8, g) && !strata::core::guard_token(cls, 4, 8, g) && strata::core::guard_token(cls, 5, 8, g) &&
          !strata::core::guard_token(cls, 6, 8, g) && !strata::core::guard_token(cls, 7, 8, g));
    check(!strata::core::guard_token(cls, -1, 8, g) && !strata::core::guard_token(cls, 8, 8, g));   // a pad id, an id past the table
    std::vector<float> own, out;
    check(strata::core::guard_bias(cls, 8, g, own, out) == 3);
    check(out.size() == 8 && out[0] == 0 && out[1] == 0 && out[2] == -3.0f && out[3] == -3.0f && out[4] == 0 && out[5] == -3.0f &&
          out[6] == 0 && out[7] == 0);
    check(strata::core::parse_logit_bias("1:2.5,2:1,3:-100", 8, own, err));   // the request's own bias stays underneath
    check(strata::core::guard_bias(cls, 8, g, own, out) == 3);
    check(out[1] == 2.5f && out[2] == -2.0f && std::isinf(out[3]) && out[3] < 0 && out[5] == -3.0f && out[0] == 0);
    ScriptGuard gs;
    check(strata::core::parse_script_guard("1:4:3:4:2", gs, err));   // C is spared (the request's own text holds C): only 2 is lowered
    check(!strata::core::guard_token(cls, 3, 8, gs) && !strata::core::guard_token(cls, 5, 8, gs) && strata::core::guard_token(cls, 2, 8, gs));
    check(strata::core::guard_bias(cls, 8, gs, {}, out) == 1 && out[2] == -3.0f && out[3] == 0 && out[5] == 0);
    check(strata::core::parse_script_guard("7:0:3:4:2", gs, err));   // a class set that every classed token can be written in: nothing lowered
    check(strata::core::guard_bias(cls, 8, gs, {}, out) == 0);

    // released rows: window 4, release 2 (g).  tail = what the reply wrote; win[0] = the fed-back head, win[1..] = the drafts
    {
        const int32_t tail[] = {1, 1, 2, 1};          // one lowered token (2) three back
        const int32_t win[] = {1, 3, 1, 1, 1, 1};     // row 1 follows a second lowered token (3)
        // row 0: last 4 of {1,1,2,1,1}       = 1,2,1,1   -> 1 hit   -> guarded
        // row 1: last 4 of {..,2,1,1,3}      = 2,1,1,3   -> 2 hits  -> released
        // row 2: last 4 of {..,1,1,3,1}      = 1,1,3,1   -> 1 hit   -> guarded
        // rows 3..5: 1 hit, 1 hit (3 leaves at row 5: 0)
        check(strata::core::guard_release_rows(cls, 8, g, tail, 4, win, 6) == 0x2u);
        const int32_t win2[] = {2, 2, 2, 1, 1, 1, 1};   // rows 0..: hits 2,3,3,3(2,2,2,1),2,1,0 -> released rows 0..4
        check(strata::core::guard_release_rows(cls, 8, g, tail, 4, win2, 7) == 0x1Fu);
        check(strata::core::guard_release_rows(cls, 8, g, nullptr, 0, win2, 7) == 0x1Eu);   // no tail: row 0 has 1 hit (the head alone)
        check(strata::core::guard_release_rows(nullptr, 8, g, tail, 4, win2, 7) == 0u);      // no table
        ScriptGuard never = g;
        never.release = 0;
        check(strata::core::guard_release_rows(cls, 8, never, tail, 4, win2, 7) == 0u);      // release 0 = never released
        never = g;
        never.window = 0;
        check(strata::core::guard_release_rows(cls, 8, never, tail, 4, win2, 7) == 0u);
        // the rows do not depend on how the reply is cut into windows: one window of 7 rows against seven windows of 1 row
        std::vector<int32_t> hist(tail, tail + 4);
        uint32_t one_by_one = 0;
        for (int t = 0; t < 7; ++t) {
            if (strata::core::guard_release_rows(cls, 8, g, hist.data(), (int64_t) hist.size(), win2 + t, 1) & 1u) one_by_one |= 1u << t;
            hist.push_back(win2[t]);
        }
        check(one_by_one == 0x1Fu);
        // a pad id (-1) and an id past the table count as plain tokens
        const int32_t win3[] = {-1, 2, 99, 2};
        check(strata::core::guard_release_rows(cls, 8, g, nullptr, 0, win3, 4) == 0x8u);
    }
    // a batch window: rows of two slots interleaved; each row counts its own slot's tokens only
    {
        const int rows[] = {0, 1, 0, 1, 0};
        const int32_t toks[] = {2, 1, 2, 1, 1};
        const int32_t tail0[] = {1, 1};
        const int32_t tail1[] = {3, 2, 1};
        check(!strata::core::guard_release_slot_row(cls, 8, g, rows, toks, 0, tail0, 2));   // slot 0: 1,1,2      -> 1 hit
        check(strata::core::guard_release_slot_row(cls, 8, g, rows, toks, 1, tail1, 3));    // slot 1: 3,2,1,1    -> 2 hits
        check(strata::core::guard_release_slot_row(cls, 8, g, rows, toks, 2, tail0, 2));    // slot 0: 1,1,2,2    -> 2 hits
        check(!strata::core::guard_release_slot_row(cls, 8, g, rows, toks, 3, tail1, 3));   // slot 1: 2,1,1,1    -> 1 hit
        check(strata::core::guard_release_slot_row(cls, 8, g, rows, toks, 4, tail0, 2));    // slot 0: 1,2,2,1    -> 2 hits
        check(!strata::core::guard_release_slot_row(nullptr, 8, g, rows, toks, 4, tail0, 2));
        // the batch rows are the solo window's rows, slot by slot: slot 0 alone (its tokens 2,2,1 after tail0) as a solo window
        const int32_t solo0[] = {2, 2, 1};
        const uint32_t solo = strata::core::guard_release_rows(cls, 8, g, tail0, 2, solo0, 3);
        const int at0[] = {0, 2, 4};
        for (int j = 0; j < 3; ++j)
            check(strata::core::guard_release_slot_row(cls, 8, g, rows, toks, at0[j], tail0, 2) == (((solo >> j) & 1u) != 0));
        // a slot reading its turn: its first rows feed prompt tokens before the reply (skip) - not counted, never released
        const int rd_rows[] = {0, 0, 0, 0, 0};
        const int32_t rd_toks[] = {2, 2, 2, 1, 2};   // three prompt tokens, the last prompt token (the fed-back head), a draft
        check(strata::core::guard_release_slot_row(cls, 8, g, rd_rows, rd_toks, 3, nullptr, 0, 0));    // counted whole: 2,2,2,1 -> 3 hits
        check(!strata::core::guard_release_slot_row(cls, 8, g, rd_rows, rd_toks, 3, nullptr, 0, 3));   // the reply alone: 1       -> 0 hits
        check(!strata::core::guard_release_slot_row(cls, 8, g, rd_rows, rd_toks, 4, nullptr, 0, 3));   // 1,2 -> 1 hit
        check(!strata::core::guard_release_slot_row(cls, 8, g, rd_rows, rd_toks, 2, nullptr, 0, 3));   // a prompt row
        check(!strata::core::guard_release_slot_row(cls, 8, g, rd_rows, rd_toks, 4, nullptr, 0, 5));   // every row a prompt row
        check(strata::core::guard_release_slot_row(cls, 8, g, rd_rows, rd_toks, 4, nullptr, 0, 2));    // 2,1,2 -> 2 hits
    }
    // --token-classes FILE: exactly one byte per token id, or no table
    {
        const std::string path = (std::filesystem::temp_directory_path() /
                                  ("strata_logit_bias_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin")).string();
        std::FILE* f = std::fopen(path.c_str(), "wb");
        check(f != nullptr && std::fwrite(cls, 1, 8, f) == 8);
        std::fclose(f);
        std::vector<uint8_t> table;
        check(strata::core::load_token_classes(path, 8, table, err) && table.size() == 8 && std::equal(table.begin(), table.end(), cls));
        for (int vocab : {0, 7, 9, 248320}) {   // another size than the vocabulary's: refused, with the reason
            err.clear();
            check(!strata::core::load_token_classes(path, vocab, table, err) && table.empty() && !err.empty());
        }
        std::filesystem::remove(path);
        err.clear();
        check(!strata::core::load_token_classes(path, 8, table, err) && table.empty() && !err.empty());   // no such file
    }
    // A table the server wrote from a real tokenizer (terminal/serve/script_guard.py): STRATA_TEST_TOKEN_CLASSES names the files
    // (';' between them).  Each loads at its own size, and the guarded array lowers exactly the tokens outside the class.  The
    // Qwen4 (Melc) and Flash-Next (Sync) vocabularies are one - 248,320 tokens - whose known ids are checked too.
    if (const char* e = std::getenv("STRATA_TEST_TOKEN_CLASSES"); e != nullptr && *e != '\0') {
        std::string all = e;
        for (size_t at = 0; at <= all.size();) {
            const size_t end = std::min(all.find(';', at), all.size());
            const std::string path = all.substr(at, end - at);
            at = end + 1;
            if (path.empty()) continue;
            std::error_code ec;
            const auto size = std::filesystem::file_size(path, ec);
            check(!ec && size > 0 && size < (1u << 30));
            const int vocab = (int) size;
            std::vector<uint8_t> table;
            check(strata::core::load_token_classes(path, vocab, table, err));
            long long lowered[4] = {0, 0, 0, 0};
            for (int k = 0; k < 4; ++k) {
                ScriptGuard real;
                check(strata::core::parse_script_guard(std::to_string(1 << k) + ":0:3:32:3", real, err));
                long long want = 0;
                for (int v = 0; v < vocab; ++v) want += table[(size_t) v] != 0xFF && (table[(size_t) v] & (1 << k)) == 0;
                std::vector<float> own_bias((size_t) vocab, 0.0f), guarded;
                own_bias[(size_t) vocab / 2] = 1.5f;
                lowered[k] = strata::core::guard_bias(table.data(), vocab, real, own_bias, guarded);
                check(lowered[k] == want && want > 0 && want < vocab && guarded.size() == (size_t) vocab);
                for (int v = 0; v < vocab; ++v)
                    check(guarded[(size_t) v] == own_bias[(size_t) v] - (strata::core::guard_token(table.data(), v, vocab, real) ? 3.0f : 0.0f));
            }
            if (vocab == 248320) {   // ids of the Qwen4 / Flash-Next vocabulary
                ScriptGuard ja, hans, ko, ja_hans;
                check(strata::core::parse_script_guard("1:0:3:32:3", ja, err) && strata::core::parse_script_guard("2:0:3:32:3", hans, err) &&
                      strata::core::parse_script_guard("8:0:3:32:3", ko, err) && strata::core::parse_script_guard("1:6:3:32:3", ja_hans, err));
                const int32_t ni_hao = 109266, konnichiwa = 85951, zhe_s = 95854, zhe_t = 96608, han_ko = 22836, guo = 95871;
                check(strata::core::guard_token(table.data(), ni_hao, vocab, ja) && strata::core::guard_token(table.data(), zhe_s, vocab, ja) &&
                      strata::core::guard_token(table.data(), han_ko, vocab, ja));
                check(!strata::core::guard_token(table.data(), konnichiwa, vocab, ja) && !strata::core::guard_token(table.data(), zhe_t, vocab, ja) &&
                      !strata::core::guard_token(table.data(), guo, vocab, ja));
                check(strata::core::guard_token(table.data(), konnichiwa, vocab, hans) && strata::core::guard_token(table.data(), zhe_t, vocab, hans) &&
                      !strata::core::guard_token(table.data(), zhe_s, vocab, hans) && !strata::core::guard_token(table.data(), ni_hao, vocab, hans));
                check(strata::core::guard_token(table.data(), konnichiwa, vocab, ko) && !strata::core::guard_token(table.data(), han_ko, vocab, ko));
                // a Japanese request that hands over Chinese text spares it: the Chinese tokens stay, Korean is still lowered
                check(!strata::core::guard_token(table.data(), ni_hao, vocab, ja_hans) && !strata::core::guard_token(table.data(), zhe_s, vocab, ja_hans) &&
                      strata::core::guard_token(table.data(), han_ko, vocab, ja_hans));
                // a reply that writes the lowered tokens on purpose lets go of the guard, and takes it back once they are fewer
                const int32_t reply[] = {konnichiwa, ni_hao, zhe_s, ni_hao, konnichiwa, konnichiwa};
                ScriptGuard ja4;   // a window of 4 reply tokens
                check(strata::core::parse_script_guard("1:0:3:4:3", ja4, err));
                check(strata::core::guard_release_rows(table.data(), vocab, ja, nullptr, 0, reply, 6) == 0x38u);    // rows 3, 4, 5
                check(strata::core::guard_release_rows(table.data(), vocab, ja4, nullptr, 0, reply, 6) == 0x18u);   // rows 3, 4; row 5 is guarded again
            }
            std::printf("logit_bias_test: %s: %d tokens; a guard that keeps ja lowers %lld, hans %lld, hant %lld, ko %lld\n", path.c_str(), vocab,
                        lowered[0], lowered[1], lowered[2], lowered[3]);
        }
    }
    std::puts("logit_bias_test: passed, including 103215 bans and the script guard");
}
